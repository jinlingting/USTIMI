"""
Build global POI transition graph and geographic proximity graph
from user check-in trajectory data.

This version focuses on graph structure construction and feature extraction.
No graph visualization is included.

Main output files kept compatible:
- graph.pkl
- graph_A.csv
- graph_X.csv
- graph_node_id2idx.txt
- graph_edge.edgelist
- valid_poi_ids.txt
- geo_graph_A.csv
- geo_graph_edge.edgelist

Additional safe output:
- geo_graph_distance.csv
- geo_graph_edge_idx.edgelist
"""

import os
import pickle
from math import cos, asin, sqrt, pi
from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# Basic utilities
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def read_csv_auto(path):
    """Read CSV with common encoding fallbacks."""
    encodings = ["utf-8-sig", "utf-8", "gb18030", "gbk"]
    last_error = None

    for enc in encodings:
        try:
            print(f"Try reading {path} with encoding: {enc}")
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            last_error = e

    raise RuntimeError(f"Failed to read {path}. Last error: {last_error}")


def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate haversine distance between two geographic points in kilometers."""
    r = 6371.0
    p = pi / 180.0

    lat1, lon1, lat2, lon2 = map(float, [lat1, lon1, lat2, lon2])

    a = (
        0.5
        - cos((lat2 - lat1) * p) / 2
        + cos(lat1 * p) * cos(lat2 * p) * (1 - cos((lon2 - lon1) * p)) / 2
    )

    return 2 * r * asin(sqrt(a))


def get_sort_columns(df):
    """Choose available columns for chronological sorting."""
    sort_cols = ["user_id", "trajectory_id"]

    if "local_time" in df.columns:
        sort_cols.append("local_time")
    elif "UTC_time" in df.columns:
        sort_cols.append("UTC_time")
    elif "timestamp" in df.columns:
        sort_cols.append("timestamp")

    return sort_cols


# ============================================================
# Global POI transition graph
# ============================================================

def normalize_transition_weights(G):
    """
    Normalize outgoing transition weights for each source POI.

    Raw count:
        c_ij

    Smoothed and normalized edge weight:
        w_ij = log(1 + c_ij) / max_j log(1 + c_ij)

    This keeps the strongest outgoing transition from each POI close to 1
    and reduces the dominance of extremely frequent transitions.
    """
    for src in G.nodes():
        out_edges = list(G.out_edges(src, data=True))
        if not out_edges:
            continue

        smoothed = [np.log1p(attr["raw_weight"]) for _, _, attr in out_edges]
        max_smoothed = max(smoothed)

        for (u, v, attr), sw in zip(out_edges, smoothed):
            attr["weight"] = sw / max_smoothed if max_smoothed > 0 else 0.0

    return G


def build_global_POI_checkin_graph(df, exclude_user=None, normalize=True):
    """
    Build user-agnostic global POI transition graph from training check-in data.

    Node:
        POI

    Directed edge:
        consecutive transition between POIs within the same user trajectory

    Edge weight:
        normalized transition strength
    """
    required_cols = [
        "user_id", "POI_id", "trajectory_id",
        "POI_catid", "POI_catid_code", "POI_catname",
        "latitude", "longitude"
    ]

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df = df.copy()

    if exclude_user is not None:
        df = df[df["user_id"] != exclude_user]

    df = df.dropna(subset=["user_id", "POI_id", "trajectory_id"])
    df = df.sort_values(get_sort_columns(df)).reset_index(drop=True)

    G = nx.DiGraph()

    # ---------- Add POI nodes ----------
    poi_info = (
        df.groupby("POI_id", as_index=False)
        .agg(
            checkin_cnt=("POI_id", "count"),
            poi_catid=("POI_catid", "first"),
            poi_catid_code=("POI_catid_code", "first"),
            poi_catname=("POI_catname", "first"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first")
        )
    )

    for _, row in poi_info.iterrows():
        G.add_node(
            row["POI_id"],
            checkin_cnt=int(row["checkin_cnt"]),
            poi_catid=row["poi_catid"],
            poi_catid_code=row["poi_catid_code"],
            poi_catname=row["poi_catname"],
            latitude=float(row["latitude"]),
            longitude=float(row["longitude"])
        )

    # ---------- Add directed transition edges ----------
    edge_counter = defaultdict(float)

    grouped = df.groupby(["user_id", "trajectory_id"], sort=False)

    for _, group in tqdm(grouped, desc="Building global POI transition graph"):
        poi_seq = group["POI_id"].tolist()

        for src, dst in zip(poi_seq[:-1], poi_seq[1:]):
            if src == dst:
                continue

            edge_counter[(src, dst)] += 1.0

    for (src, dst), cnt in edge_counter.items():
        G.add_edge(src, dst, raw_weight=cnt, weight=cnt)

    if normalize:
        G = normalize_transition_weights(G)

    return G


# ============================================================
# Geographic proximity graph
# ============================================================

def build_geo_proximity_graph(df, dist_threshold=1.0, sigma=None):
    """
    Build a POI geographic proximity graph.

    Two POIs are connected if their distance is no larger than dist_threshold.

    Edge weight:
        exp(-d / sigma)

    If sigma is None, sigma is set to dist_threshold.
    """
    if sigma is None:
        sigma = dist_threshold

    poi_df = (
        df.dropna(subset=["POI_id", "latitude", "longitude"])
        .drop_duplicates("POI_id")
        [["POI_id", "latitude", "longitude", "POI_catid_code", "POI_catname"]]
        .reset_index(drop=True)
    )

    poi_ids = poi_df["POI_id"].tolist()
    coords = poi_df[["latitude", "longitude"]].to_numpy(dtype=float)

    n_poi = len(poi_ids)
    print(f"Valid POI count for geographic graph: {n_poi}")

    G_geo = nx.Graph()

    for _, row in poi_df.iterrows():
        G_geo.add_node(
            row["POI_id"],
            latitude=float(row["latitude"]),
            longitude=float(row["longitude"]),
            poi_catid_code=row["POI_catid_code"],
            poi_catname=row["POI_catname"]
        )

    dist_mat = np.zeros((n_poi, n_poi), dtype=np.float32)
    adj_mat = np.zeros((n_poi, n_poi), dtype=np.float32)

    for i in tqdm(range(n_poi), desc="Building geographic proximity graph"):
        lat1, lon1 = coords[i]

        for j in range(i + 1, n_poi):
            lat2, lon2 = coords[j]
            dist = haversine_distance(lat1, lon1, lat2, lon2)

            dist_mat[i, j] = dist
            dist_mat[j, i] = dist

            if dist <= dist_threshold:
                weight = float(np.exp(-dist / sigma))

                adj_mat[i, j] = weight
                adj_mat[j, i] = weight

                G_geo.add_edge(
                    poi_ids[i],
                    poi_ids[j],
                    distance=dist,
                    weight=weight
                )

    return G_geo, poi_ids, dist_mat, adj_mat


# ============================================================
# Save transition graph
# ============================================================

def save_graph_to_csv(G, dst_dir):
    """
    Save transition graph to adjacency matrix and node feature file.

    Kept compatible with the original output:
    - graph_A.csv
    - graph_X.csv
    """
    ensure_dir(dst_dir)

    nodelist = list(G.nodes())

    A = nx.to_numpy_array(G, nodelist=nodelist, weight="weight")
    np.savetxt(os.path.join(dst_dir, "graph_A.csv"), A, delimiter=",")

    with open(os.path.join(dst_dir, "graph_X.csv"), "w", encoding="utf-8") as f:
        print(
            "node_name/poi_id,checkin_cnt,poi_catid,poi_catid_code,poi_catname,latitude,longitude",
            file=f
        )

        for node in nodelist:
            attr = G.nodes[node]

            print(
                f"{node},"
                f"{attr.get('checkin_cnt', 0)},"
                f"{attr.get('poi_catid', '')},"
                f"{attr.get('poi_catid_code', '')},"
                f"{attr.get('poi_catname', '')},"
                f"{attr.get('latitude', '')},"
                f"{attr.get('longitude', '')}",
                file=f
            )


def save_graph_to_pickle(G, dst_dir):
    ensure_dir(dst_dir)

    with open(os.path.join(dst_dir, "graph.pkl"), "wb") as f:
        pickle.dump(G, f)


def save_graph_edgelist(G, dst_dir):
    """
    Save indexed transition edge list.

    Format:
        src_idx dst_idx weight
    """
    ensure_dir(dst_dir)

    nodelist = list(G.nodes())
    node_id2idx = {node: idx for idx, node in enumerate(nodelist)}

    with open(os.path.join(dst_dir, "graph_node_id2idx.txt"), "w", encoding="utf-8") as f:
        for node, idx in node_id2idx.items():
            print(f"{node},{idx}", file=f)

    with open(os.path.join(dst_dir, "graph_edge.edgelist"), "w", encoding="utf-8") as f:
        for src, dst, attr in G.edges(data=True):
            src_idx = node_id2idx[src]
            dst_idx = node_id2idx[dst]
            weight = attr.get("weight", 1.0)

            print(f"{src_idx} {dst_idx} {weight}", file=f)


# ============================================================
# Save geographic graph
# ============================================================

def save_geo_graph(G_geo, poi_ids, dist_mat, adj_mat, dst_dir):
    """
    Save geographic proximity graph.

    Kept compatible:
    - valid_poi_ids.txt
    - geo_graph_A.csv
    - geo_graph_edge.edgelist

    Additional:
    - geo_graph_distance.csv
    - geo_graph_edge_idx.edgelist
    """
    ensure_dir(dst_dir)

    # Save adjacency weight matrix for model input.
    np.savetxt(os.path.join(dst_dir, "geo_graph_A.csv"), adj_mat, delimiter=",")

    # Save raw distance matrix for analysis or debugging.
    np.savetxt(os.path.join(dst_dir, "geo_graph_distance.csv"), dist_mat, delimiter=",")

    with open(os.path.join(dst_dir, "valid_poi_ids.txt"), "w", encoding="utf-8") as f:
        for poi_id in poi_ids:
            print(poi_id, file=f)

    poi_id2idx = {poi_id: idx for idx, poi_id in enumerate(poi_ids)}

    # Keep original style: POI_id POI_id weight.
    with open(os.path.join(dst_dir, "geo_graph_edge.edgelist"), "w", encoding="utf-8") as f:
        for src, dst, attr in G_geo.edges(data=True):
            weight = attr.get("weight", 1.0)
            print(f"{src} {dst} {weight}", file=f)

    # Additional indexed style: idx idx weight.
    with open(os.path.join(dst_dir, "geo_graph_edge_idx.edgelist"), "w", encoding="utf-8") as f:
        for src, dst, attr in G_geo.edges(data=True):
            weight = attr.get("weight", 1.0)
            print(f"{poi_id2idx[src]} {poi_id2idx[dst]} {weight}", file=f)


# ============================================================
# Load functions kept compatible
# ============================================================

def load_graph_adj_mtx(path):
    """
    A.shape: (num_node, num_node)
    Edge from row_index to col_index with weight.
    """
    return np.loadtxt(path, delimiter=",")


def load_graph_node_features(
    path,
    feature1="checkin_cnt",
    feature2="poi_catid_code",
    feature3="latitude",
    feature4="longitude"
):
    """
    X.shape: (num_node, 4)
    Default features:
    - check-in count
    - category code
    - latitude
    - longitude
    """
    df = pd.read_csv(path)
    return df[[feature1, feature2, feature3, feature4]].to_numpy()


# ============================================================
# Statistics
# ============================================================

def print_graph_statistics(G, name="Graph"):
    print(f"\n===== {name} =====")
    print(f"Num of nodes: {G.number_of_nodes()}")
    print(f"Num of edges: {G.number_of_edges()}")

    degrees = [d for _, d in G.degree()]
    if degrees:
        print(f"Node degree mean: {np.mean(degrees):.2f}")
        for p in [0, 20, 40, 60, 80, 100]:
            print(f"Node degree {p} percentile: {np.percentile(degrees, p):.2f}")

    edge_weights = [attr.get("weight", 1.0) for _, _, attr in G.edges(data=True)]
    if edge_weights:
        print(f"Edge weight mean: {np.mean(edge_weights):.4f}")
        for p in [0, 20, 40, 60, 80, 100]:
            print(f"Edge weight {p} percentile: {np.percentile(edge_weights, p):.4f}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    dst_dir = r"dataset/SH"
    train_path = os.path.join(dst_dir, "SH_train.csv")

    train_df = read_csv_auto(train_path)

    print("Build global POI check-in transition graph -------------------")
    G = build_global_POI_checkin_graph(
        train_df,
        exclude_user=None,
        normalize=True
    )

    print_graph_statistics(G, "Global POI transition graph")

    print("\nBuild geographic proximity graph -----------------------------")
    G_geo, valid_poi_ids, dist_mat, geo_adj_mat = build_geo_proximity_graph(
        train_df,
        dist_threshold=1.0,
        sigma=1.0
    )

    print_graph_statistics(G_geo, "Geographic proximity graph")

    print("\nSave graph files ---------------------------------------------")
    save_graph_to_pickle(G, dst_dir)
    save_graph_to_csv(G, dst_dir)
    save_graph_edgelist(G, dst_dir)

    save_geo_graph(
        G_geo,
        valid_poi_ids,
        dist_mat,
        geo_adj_mat,
        dst_dir
    )

    print("\nDone.")