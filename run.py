import logging
import os
import pathlib
import pickle
import zipfile
from pathlib import Path
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.preprocessing import OneHotEncoder
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from dataloader import load_POI_POI_graph_adj_mtx, load_POI_POI_node_features
from modul import UserEmbeddings, NodeAttnMap, GraphSAGENet, CategoryEmbeddings, FuseEmbeddings, DualMambaTransformer, IntegratedModel, GeographicalGCNTrainer
from arg_parse import parameter_parser
from utils import increment_path, calculate_laplacian_matrix, zipdir, top_k_acc_last_timestep, \
    mAP_metric_last_timestep, MRR_metric_last_timestep, maksed_mse_loss, ndcg_at_k


def read_csv_with_fallback(path, encodings=("utf-8-sig", "utf-8", "gb18030", "gbk")):
    """
    Read a CSV using several common encodings.

    Chinese check-in datasets are often saved as UTF-8/UTF-8-SIG or GB18030.
    Using GBK unconditionally can therefore raise UnicodeDecodeError.
    """
    last_error = None
    for encoding in encodings:
        try:
            df = pd.read_csv(path, encoding=encoding)
            logging.info(f"Successfully read {path} with encoding: {encoding}")
            print(f"Successfully read {path} with encoding: {encoding}")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
            logging.warning(f"Failed to read {path} with encoding {encoding}: {exc}")
        except LookupError as exc:
            last_error = exc
            logging.warning(f"Unknown encoding {encoding} for {path}: {exc}")

    raise UnicodeDecodeError(
        getattr(last_error, "encoding", "unknown"),
        getattr(last_error, "object", b""),
        getattr(last_error, "start", 0),
        getattr(last_error, "end", 1),
        f"Unable to decode {path} with encodings: {encodings}"
    )



def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.save_dir = increment_path(Path(args.project) / args.name, exist_ok=args.exist_ok, sep='-')
    if not os.path.exists(args.save_dir): os.makedirs(args.save_dir)

    # Setup logger
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s %(message)s',
                        datefmt='%Y/%m/%d %H:%M',
                        filename=os.path.join(args.save_dir, f"log_training.txt"),
                        filemode='w')
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s %(message)s', datefmt='%Y/%m/%d %H:%M')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)
    logging.getLogger('matplotlib.font_manager').disabled = True

    # Save run settings
    logging.info(args)
    with open(os.path.join(args.save_dir, 'args.yaml'), 'w') as f:
        yaml.dump(vars(args), f, sort_keys=False)

    # Save python code
    zipf = zipfile.ZipFile(os.path.join(args.save_dir, 'code.zip'), 'w', zipfile.ZIP_DEFLATED)
    zipdir(pathlib.Path().absolute(), zipf, include_format=['.py'])
    zipf.close()

    # %% ====================== Load data ======================
    # Read check-in train data
    train_df = read_csv_with_fallback(args.data_train)
    val_df = read_csv_with_fallback(args.data_val)

    # Build POI graph (built from train_df)
    print('Loading POI graph...')
    raw_A = load_POI_POI_graph_adj_mtx(args.data_POI_adj_mtx)
    raw_X = load_POI_POI_node_features(args.data_POI_node_feats,
                                     args.feature1,
                                     args.feature2,
                                     args.feature3,
                                     args.feature4)
    logging.info(
        f"raw_X.shape: {raw_X.shape}; "
        f"Four features: {args.feature1}, {args.feature2}, {args.feature3}, {args.feature4}.")
    logging.info(f"raw_A.shape: {raw_A.shape}; Edge from row_index to col_index with weight (frequency).")
    num_pois = raw_X.shape[0]

    # One-hot encoding poi categories
    logging.info('One-hot encoding poi categories id')
    one_hot_encoder = OneHotEncoder()
    cat_list = list(raw_X[:, 1])
    one_hot_encoder.fit(list(map(lambda x: [x], cat_list)))
    one_hot_rlt = one_hot_encoder.transform(list(map(lambda x: [x], cat_list))).toarray()
    num_cats = one_hot_rlt.shape[-1]
    X = np.zeros((num_pois, raw_X.shape[-1] - 1 + num_cats), dtype=np.float32)
    X[:, 0] = raw_X[:, 0]
    X[:, 1:num_cats + 1] = one_hot_rlt
    float_columns = []
    for i in range(2, raw_X.shape[1]):
        try:
            raw_X[:, i].astype(np.float32)
            float_columns.append(i)
        except ValueError:
            logging.warning(f"Column {i} contains non-numeric data and will be skipped.")

            # 仅选择可以转换的列并填充 X
    X[:, num_cats + 1:num_cats + 1 + len(float_columns)] = raw_X[:, float_columns].astype(np.float32)

    logging.info(f'POI categories: {list(one_hot_encoder.categories_[0])}')
    # Save ont-hot encoder
    with open(os.path.join(args.save_dir, 'one-hot-encoder.pkl'), "wb") as f:
        pickle.dump(one_hot_encoder, f)

    # Normalization
    print('Laplician matrix...')
    A = calculate_laplacian_matrix(raw_A, mat_type='hat_rw_normd_lap_mat')

    # POI id to index
    # nodes_df = pd.read_csv(args.data_POI_node_feats)
    nodes_df = read_csv_with_fallback(args.data_POI_node_feats)
    poi_ids = list(set(nodes_df['node_name/poi_id'].tolist()))
    poi_id2idx_dict = dict(zip(poi_ids, range(len(poi_ids))))

    # Cat id to index
    cat_ids = list(set(nodes_df[args.feature2].tolist()))
    cat_id2idx_dict = dict(zip(cat_ids, range(len(cat_ids))))

    # Poi idx to cat idx
    poi_idx2cat_idx_dict = {}
    for i, row in nodes_df.iterrows():
        poi_idx2cat_idx_dict[poi_id2idx_dict[row['node_name/poi_id']]] = \
            cat_id2idx_dict[row[args.feature2]]

    # User id to index
    user_ids = [str(each) for each in list(set(train_df['user_id'].to_list()))]
    user_id2idx_dict = dict(zip(user_ids, range(len(user_ids))))
    logging.info(f"num_users: {len(user_id2idx_dict)}")

    # Print user-trajectories count
    traj_list = list(set(train_df['trajectory_id'].tolist()))

    # %% ====================== Define Dataset ======================
    class TrajectoryDatasetTrain(Dataset):
        def __init__(self, train_df):
            self.df = train_df
            self.traj_seqs = []  # traj id: user id + traj no.
            self.input_seqs = []
            self.label_seqs = []

            for traj_id in tqdm(set(train_df['trajectory_id'].tolist())):
                traj_df = train_df[train_df['trajectory_id'] == traj_id]
                poi_ids = traj_df['POI_id'].to_list()
                poi_idxs = [poi_id2idx_dict[each] for each in poi_ids]
                time_feature = traj_df[args.time_feature].to_list()

                input_seq = []
                label_seq = []
                for i in range(len(poi_idxs) - 1):
                    input_seq.append((poi_idxs[i], time_feature[i]))
                    label_seq.append((poi_idxs[i + 1], time_feature[i + 1]))

                if len(input_seq) < args.short_traj_thres:
                    continue

                self.traj_seqs.append(traj_id)
                self.input_seqs.append(input_seq)
                self.label_seqs.append(label_seq)

        def __len__(self):
            assert len(self.input_seqs) == len(self.label_seqs) == len(self.traj_seqs)
            return len(self.traj_seqs)

        def __getitem__(self, index):
            return (self.traj_seqs[index], self.input_seqs[index], self.label_seqs[index])

    class TrajectoryDatasetVal(Dataset):
        def __init__(self, df):
            self.df = df
            self.traj_seqs = []
            self.input_seqs = []
            self.label_seqs = []

            for traj_id in tqdm(set(df['trajectory_id'].tolist())):
                user_id = traj_id.split('_')[0]

                # Ignore user if not in training set
                if user_id not in user_id2idx_dict.keys():
                    continue

                # Ger POIs idx in this trajectory
                traj_df = df[df['trajectory_id'] == traj_id]
                poi_ids = traj_df['POI_id'].to_list()
                poi_idxs = []
                time_feature = traj_df[args.time_feature].to_list()

                for each in poi_ids:
                    if each in poi_id2idx_dict.keys():
                        poi_idxs.append(poi_id2idx_dict[each])
                    else:
                        # Ignore poi if not in training set
                        continue

                # Construct input seq and label seq
                input_seq = []
                label_seq = []
                for i in range(len(poi_idxs) - 1):
                    input_seq.append((poi_idxs[i], time_feature[i]))
                    label_seq.append((poi_idxs[i + 1], time_feature[i + 1]))

                # Ignore seq if too short
                if len(input_seq) < args.short_traj_thres:
                    continue

                self.input_seqs.append(input_seq)
                self.label_seqs.append(label_seq)
                self.traj_seqs.append(traj_id)

        def __len__(self):
            assert len(self.input_seqs) == len(self.label_seqs) == len(self.traj_seqs)
            return len(self.traj_seqs)

        def __getitem__(self, index):
            return (self.traj_seqs[index], self.input_seqs[index], self.label_seqs[index])

    # %% ====================== Define dataloader ======================
    print('Prepare dataloader...')

    train_dataset = TrajectoryDatasetTrain(train_df)
    val_dataset = TrajectoryDatasetVal(val_df)

    train_loader = DataLoader(train_dataset,
                              batch_size=args.batch,
                              shuffle=True, drop_last=False,
                              pin_memory=True, num_workers=args.workers,
                              collate_fn=lambda x: x)
    val_loader = DataLoader(val_dataset,
                            batch_size=args.batch,
                            shuffle=False, drop_last=False,
                            pin_memory=True, num_workers=args.workers,
                            collate_fn=lambda x: x)

    # %% ====================== Build Models ======================
    # Model1: POI embedding model
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(X)
        A = torch.from_numpy(A)
    X = X.to(device=args.device, dtype=torch.float)
    A = A.to(device=args.device, dtype=torch.float)

    args.gcn_POI_nfeat = X.shape[1]

    poi_embed_model = GraphSAGENet(
        ninput=args.gcn_POI_nfeat,
        nhid=args.gcn_nhid,
        noutput=args.poi_embed_dim,
        dropout=args.gcn_dropout
    )

    # Node Attn Model
    node_attn_model = NodeAttnMap(in_features=X.shape[1], nhid=args.node_attn_nhid, use_mask=False)

    # %% Model2: User embedding model, nn.embedding
    num_users = len(user_id2idx_dict)
    user_embed_model= UserEmbeddings(num_users, args.user_embed_dim)

    # %% Model3: Time Model
    time_embed_model = IntegratedModel(time2vec_out_dim=32, chronos_input_dim=32, chronos_output_dim=64).to(device=args.device)

    dataset_valid_poi_path = os.path.join(os.path.dirname(args.data_train), "valid_poi_ids.txt")
    valid_poi_id_path = args.valid_poi_id_path
    if os.path.exists(dataset_valid_poi_path):
        configured_dir = os.path.normpath(os.path.dirname(valid_poi_id_path))
        train_dir = os.path.normpath(os.path.dirname(args.data_train))
        if configured_dir != train_dir:
            logging.warning(
                f"valid_poi_id_path ({valid_poi_id_path}) does not match training dataset directory "
                f"({train_dir}); using {dataset_valid_poi_path} instead."
            )
            valid_poi_id_path = dataset_valid_poi_path

    with open(valid_poi_id_path, 'r', encoding='utf-8') as f:
        valid_poi_ids = [line.strip() for line in f if line.strip()]

    poi_id_map = {poi_id: idx for idx, poi_id in enumerate(valid_poi_ids)}
    geo_edges = []
    with open(args.geo_edge_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            src, dst = parts[0], parts[1]
            if src in poi_id_map and dst in poi_id_map:
                geo_edges.append((poi_id_map[src], poi_id_map[dst]))

    geo_edges = list(dict.fromkeys(geo_edges))
    if len(geo_edges) == 0:
        raise ValueError("No valid geographic edges were loaded. Check geo_edge_path and valid_poi_id_path.")

    dist_mat = np.loadtxt(args.geo_adj_path, delimiter=',')
    edge_index = torch.tensor(geo_edges, dtype=torch.long).t().contiguous().to(args.device)
    dist_weight = torch.tensor([dist_mat[s, d] for s, d in geo_edges], dtype=torch.float, device=args.device)

    n_poi = len(valid_poi_ids)

    # Keep the geographical embedding dimension consistent with --geo-embed-dim.
    # With the current settings, geo_embed_dim=128, so geo_gcn_model must output 128-D
    # embeddings instead of the previous hard-coded/default 64-D embeddings.
    embed_dim = args.geo_embed_dim
    gcn_num = getattr(args, 'geo_gcn_layers', 2)
    dist_vec = np.ones(n_poi, dtype=np.float32)
    geo_gcn_model = GeographicalGCNTrainer(n_poi, embed_dim, edge_index, dist_vec, gcn_num, device=args.device).to(args.device)
    logging.info(f"Geo graph: nodes={n_poi}, edges={len(geo_edges)}")

    # %% Model4: Category embedding model
    cat_embed_model = CategoryEmbeddings(num_cats, args.cat_embed_dim)

    # %% Model5: Embedding fusion models
    embed_fuse_model1 = FuseEmbeddings(args.user_embed_dim, args.poi_embed_dim)
    embed_fuse_model2 = FuseEmbeddings(args.time_embed_dim, args.cat_embed_dim)

    # The output of embed_fuse_model2 has dimension
    context_embed_dim = args.time_embed_dim + args.cat_embed_dim
    embed_fuse_model3 = FuseEmbeddings(context_embed_dim, args.geo_embed_dim)

    # %% Model6: Sequence model
    args.seq_input_embed = (
        args.poi_embed_dim
        + args.user_embed_dim
        + args.time_embed_dim
        + args.cat_embed_dim
        + args.geo_embed_dim
    )

    logging.info(
        f"Embedding dimensions | user={args.user_embed_dim}, poi={args.poi_embed_dim}, "
        f"time={args.time_embed_dim}, cat={args.cat_embed_dim}, geo={args.geo_embed_dim}, "
        f"seq_input={args.seq_input_embed}"
    )

    seq_model = DualMambaTransformer(num_pois,
                           num_cats,
                           args.seq_input_embed,
                           args.Mamba_nhead,
                           args.Mamba_nhid,
                           args.Mamba_nlayers,
                           dropout=args.Mamba_dropout)

    # Define overall loss and optimizer
    log_vars = nn.Parameter(torch.tensor([math.log(1.0) , math.log(1.0), math.log(0.1)], device=args.device, requires_grad=True))
    optimizer = optim.AdamW([
        {'params': poi_embed_model.parameters()},
        {'params': node_attn_model.parameters()},
        {'params': user_embed_model.parameters()},
        {'params': time_embed_model.parameters()},
        {'params': geo_gcn_model.parameters()},
        {'params': cat_embed_model.parameters()},
        {'params': embed_fuse_model1.parameters()},
        {'params': embed_fuse_model2.parameters()},
        {'params': embed_fuse_model3.parameters()},
        {'params': seq_model.parameters()},
        {'params': log_vars}
    ], lr=args.lr, weight_decay=args.weight_decay)

    criterion_poi = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=args.label_smoothing)
    criterion_cat = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=args.label_smoothing)
    criterion_time = maksed_mse_loss

    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', verbose=True, factor=args.lr_scheduler_factor)

    metric_keys = [
        'loss', 'poi_loss', 'time_loss', 'cat_loss',
        'top1', 'top5', 'top10', 'top20',
        'NDCG1', 'NDCG5', 'NDCG10', 'NDCG20',
        'mAP20', 'MRR'
    ]

    def new_meter():
        return {k: [] for k in metric_keys}

    def meter_append(meter, **kwargs):
        for k, v in kwargs.items():
            if k in meter:
                meter[k].append(float(v))

    def meter_mean(meter):
        return {k: float(np.mean(v)) if len(v) else 0.0 for k, v in meter.items()}

    def calc_batch_metrics(y_true, y_score, seq_lens):
        totals = {k: 0.0 for k in ['top1', 'top5', 'top10', 'top20', 'NDCG1', 'NDCG5', 'NDCG10', 'NDCG20', 'mAP20', 'MRR']}
        batch_size = max(len(seq_lens), 1)
        for label_pois, pred_pois, seq_len in zip(y_true, y_score, seq_lens):
            label_pois = label_pois[:seq_len]
            pred_pois = pred_pois[:seq_len, :]
            totals['top1'] += top_k_acc_last_timestep(label_pois, pred_pois, k=1)
            totals['top5'] += top_k_acc_last_timestep(label_pois, pred_pois, k=5)
            totals['top10'] += top_k_acc_last_timestep(label_pois, pred_pois, k=10)
            totals['top20'] += top_k_acc_last_timestep(label_pois, pred_pois, k=20)
            totals['NDCG1'] += ndcg_at_k(label_pois, pred_pois, k=1)
            totals['NDCG5'] += ndcg_at_k(label_pois, pred_pois, k=5)
            totals['NDCG10'] += ndcg_at_k(label_pois, pred_pois, k=10)
            totals['NDCG20'] += ndcg_at_k(label_pois, pred_pois, k=20)
            totals['mAP20'] += mAP_metric_last_timestep(label_pois, pred_pois, k=20)
            totals['MRR'] += MRR_metric_last_timestep(label_pois, pred_pois)
        return {k: v / batch_size for k, v in totals.items()}

    def format_epoch_log(epoch, train_m, val_m, weights, best_score):
        return (
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={train_m['loss']:.4f}, val_loss={val_m['loss']:.4f} | "
            f"train@1/5/10/20={train_m['top1']:.4f}/{train_m['top5']:.4f}/{train_m['top10']:.4f}/{train_m['top20']:.4f} | "
            f"val@1/5/10/20={val_m['top1']:.4f}/{val_m['top5']:.4f}/{val_m['top10']:.4f}/{val_m['top20']:.4f} | "
            f"val_NDCG@10/20={val_m['NDCG10']:.4f}/{val_m['NDCG20']:.4f} | "
            f"val_MRR={val_m['MRR']:.4f}, best={best_score:.4f} | "
            f"w_poi/cat/time={weights[0]:.3f}/{weights[1]:.3f}/{weights[2]:.3f}"
        )

    # %% Tool functions for training
    def input_traj_to_embeddings(sample, geo_gcn_model, poi_embeddings, edge_index, dist_weight):
        # Parse sample
        traj_id = sample[0]
        # input_seq = [each[0] for each in sample[1]]
        input_seq = torch.LongTensor([each[0] for each in sample[1]]).to(device=args.device)
        # input_seq_time = [each[1] for each in sample[1]]
        input_seq_time = torch.FloatTensor([each[1] for each in sample[1]]).to(device=args.device)

        # Initialize input_seq_cat and handle missing keys
        input_seq_cat = []
        for each in input_seq:
            try:
                # 将 tensor 转换为整数进行字典查找
                input_seq_cat.append(poi_idx2cat_idx_dict[each.item()])
            except KeyError:
                print(f"Warning: Key {each.item()} not found in poi_idx2cat_idx_dict. Using default value (e.g., 0).")
                input_seq_cat.append(0)  # 使用默认值，或根据情况处理

        # User to embedding
        user_id = traj_id.split('_')[0]
        user_idx = user_id2idx_dict[user_id]
        input = torch.LongTensor([user_idx]).to(device=args.device)

        user_embedding = user_embed_model(input)
        user_embedding = torch.squeeze(user_embedding)

        # POI to embedding and fuse embeddings
        input_seq_embed = []

        # 正确调用Geo-GCN模型获取地理嵌入
        geo_embedding = geo_gcn_model if torch.is_tensor(geo_gcn_model) else geo_gcn_model(edge_index, dist_weight)  # support precomputed geo embedding

        for idx in range(len(input_seq)):
            poi_embedding = poi_embeddings[input_seq[idx]]
            poi_embedding = torch.squeeze(poi_embedding).to(device=args.device)

            if input_seq[idx] >= geo_embedding.size(0):
                print(f"Warning: Index {input_seq[idx]} is out of bounds, adjusting.")
                input_seq[idx] = geo_embedding.size(0) - 1  # 替换为合理的索引，确保不越界

            # 获取地理嵌入
            geo_embed = geo_embedding[input_seq[idx]]

            # Time to vector
            time_embedding = time_embed_model(
                torch.tensor([input_seq_time[idx]], dtype=torch.float).to(device=args.device))
            time_embedding = torch.squeeze(time_embedding).to(device=args.device)

            # 确保 time_embedding 是 2D
            if time_embedding.dim() == 1:
                time_embedding = time_embedding.unsqueeze(0)

                # Category to embedding
            cat_idx = torch.LongTensor([input_seq_cat[idx]]).to(device=args.device)
            cat_embedding = cat_embed_model(cat_idx)
            cat_embedding = torch.squeeze(cat_embedding)

            # 确保 embedding 是 2D
            if cat_embedding.dim() == 1:
                cat_embedding = cat_embedding.unsqueeze(0)

                # Fuse user+poi embeds
            fused_embedding1 = embed_fuse_model1(user_embedding, poi_embedding)
            fused_embedding2 = embed_fuse_model2(time_embedding, cat_embedding)

            geo_embed = geo_embed.unsqueeze(0)

            # Concatenate geo_embed with fused time-category context.
            # Expected dimensions with the current parameter settings:
            # fused_embedding2: [1, 128], geo_embed: [1, 128].
            if fused_embedding2.size(-1) != context_embed_dim:
                raise RuntimeError(
                    f"Unexpected time-category fusion dimension: "
                    f"got {fused_embedding2.size(-1)}, expected {context_embed_dim}."
                )
            if geo_embed.size(-1) != args.geo_embed_dim:
                raise RuntimeError(
                    f"Unexpected geographical embedding dimension: "
                    f"got {geo_embed.size(-1)}, expected {args.geo_embed_dim}."
                )

            fused_embedding2 = embed_fuse_model3(fused_embedding2, geo_embed)

            # Concat time, cat after user+poi
            # concat_embedding = torch.cat((fused_embedding1, fused_embedding2), dim=-1)
            concat_embedding = torch.cat(
                (fused_embedding1.to(args.device), fused_embedding2.to(args.device)),
                dim=-1
            )

            if concat_embedding.size(-1) != args.seq_input_embed:
                raise RuntimeError(
                    f"Final sequence embedding dimension mismatch: "
                    f"got {concat_embedding.size(-1)}, expected {args.seq_input_embed}."
                )

            # Save final embed
            input_seq_embed.append(concat_embedding)

        return input_seq_embed


    # Short-term transition/context prior for POI reranking.
    # It connects the global transition graph with each user's recent trajectory window.
    trans_np = np.asarray(raw_A, dtype=np.float32)
    trans_np = np.log1p(np.maximum(trans_np, 0.0))
    row_sum = trans_np.sum(axis=1, keepdims=True) + 1e-12
    trans_np = trans_np / row_sum
    transition_prior_mtx = torch.tensor(trans_np, dtype=torch.float32, device=args.device)
    poi_cat_tensor = torch.zeros(num_pois, dtype=torch.long, device=args.device)
    for _poi_idx, _cat_idx in poi_idx2cat_idx_dict.items():
        if 0 <= int(_poi_idx) < num_pois:
            poi_cat_tensor[int(_poi_idx)] = int(_cat_idx)

    def build_short_context_prior(batch_input_seqs, seq_len_max):
        """Build additive prior logits from recent POI transitions, category context and repeat visits."""
        eps = 1e-8
        B = len(batch_input_seqs)
        prior = torch.zeros((B, seq_len_max, num_pois), dtype=torch.float32, device=args.device)
        gamma = 0.75
        for b, seq in enumerate(batch_input_seqs):
            for t in range(len(seq)):
                hist = seq[max(0, t + 1 - args.short_window): t + 1]
                if not hist:
                    continue
                hidx = torch.tensor(hist, dtype=torch.long, device=args.device)
                decay = torch.pow(torch.tensor(gamma, device=args.device), torch.arange(len(hist) - 1, -1, -1, device=args.device).float())
                trans_score = (transition_prior_mtx[hidx] * decay[:, None]).sum(dim=0) / (decay.sum() + eps)
                rep_score = torch.zeros(num_pois, dtype=torch.float32, device=args.device)
                rep_score[hidx] = 1.0
                # category consistency: candidates whose category appears in the recent window get a small bonus
                hist_cats = poi_cat_tensor[hidx]
                cat_score = torch.isin(poi_cat_tensor, hist_cats).float() if hasattr(torch, 'isin') else torch.zeros_like(rep_score)
                score = trans_score + args.repeat_weight * rep_score + args.cat_context_weight * cat_score
                score = score / (score.sum() + eps)
                prior[b, t] = torch.log(score.clamp_min(eps)) / max(args.prior_temperature, eps)
        return prior

    # %% ====================== Train ======================
    # Put all trainable modules into a list to avoid repeated train/eval/to calls.
    models = [
        poi_embed_model,
        node_attn_model,
        user_embed_model,
        time_embed_model,
        cat_embed_model,
        geo_gcn_model,
        embed_fuse_model1,
        embed_fuse_model2,
        embed_fuse_model3,
        seq_model,
    ]
    models = [m.to(args.device) for m in models]
    (
        poi_embed_model,
        node_attn_model,
        user_embed_model,
        time_embed_model,
        cat_embed_model,
        geo_gcn_model,
        embed_fuse_model1,
        embed_fuse_model2,
        embed_fuse_model3,
        seq_model,
    ) = models


    metric_keys = [
        "loss", "poi_loss", "time_loss", "cat_loss",
        "top1", "top5", "top10", "top20",
        "NDCG1", "NDCG5", "NDCG10", "NDCG20",
        "mAP20", "MRR",
    ]
    history = {
        "train": {k: [] for k in metric_keys},
        "val": {k: [] for k in metric_keys},
    }

    max_val_score = -np.inf


    def set_model_mode(train_flag=True):
        for model in models:
            model.train() if train_flag else model.eval()


    def mean_dict(items):
        """Average a list of metric dictionaries."""
        return {k: float(np.mean([x[k] for x in items])) for k in items[0]}




    def format_epoch_log(epoch, train_m, val_m, weights, best_score):
        return (
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={train_m['loss']:.4f}, val_loss={val_m['loss']:.4f} | "
            f"train@1/5/10/20={train_m['top1']:.4f}/{train_m['top5']:.4f}/"
            f"{train_m['top10']:.4f}/{train_m['top20']:.4f} | "
            f"val@1/5/10/20={val_m['top1']:.4f}/{val_m['top5']:.4f}/"
            f"{val_m['top10']:.4f}/{val_m['top20']:.4f} | "
            f"val_NDCG@10/20={val_m['NDCG10']:.4f}/{val_m['NDCG20']:.4f} | "
            f"val_MRR={val_m['MRR']:.4f} | best={best_score:.4f} | "
            f"w_poi/cat/time={weights[0]:.4f}/{weights[1]:.4f}/{weights[2]:.4f}"
        )


    def append_history(split, metrics):
        for k in metric_keys:
            history[split][k].append(metrics[k])


    def save_metric_history():
        """Save metrics in the same readable format as the original code, but without repeated blocks."""
        for split in ["train", "val"]:
            out_path = os.path.join(args.save_dir, f"metrics-{split}.txt")
            with open(out_path, "w", encoding="utf-8") as f:
                for k, values in history[split].items():
                    values = [float(f"{v:.4f}") for v in values]
                    print(f"{split}_epochs_{k}_list={values}", file=f)



    def prepare_batch(batch, poi_embeddings, geo_embeddings):
        """Build padded tensors for both training and validation."""
        batch_input_seqs = []
        batch_seq_lens = []
        batch_seq_embeds = []
        batch_seq_labels_poi = []
        batch_seq_labels_time = []
        batch_seq_labels_cat = []

        for sample in batch:
            input_seq = [x[0] for x in sample[1]]
            label_seq = [x[0] for x in sample[2]]
            label_seq_time = [x[1] for x in sample[2]]
            label_seq_cats = [poi_idx2cat_idx_dict.get(p, 0) for p in label_seq]

            input_seq_embed = torch.stack(
                input_traj_to_embeddings(
                    sample,
                    geo_embeddings,
                    poi_embeddings,
                    edge_index,
                    dist_weight,
                )
            )

            batch_input_seqs.append(input_seq)
            batch_seq_lens.append(len(input_seq))
            batch_seq_embeds.append(input_seq_embed)
            batch_seq_labels_poi.append(torch.LongTensor(label_seq))
            batch_seq_labels_time.append(torch.FloatTensor(label_seq_time))
            batch_seq_labels_cat.append(torch.LongTensor(label_seq_cats))

        x = pad_sequence(batch_seq_embeds, batch_first=True, padding_value=-1)
        y_poi = pad_sequence(batch_seq_labels_poi, batch_first=True, padding_value=-1)
        y_time = pad_sequence(batch_seq_labels_time, batch_first=True, padding_value=-1)
        y_cat = pad_sequence(batch_seq_labels_cat, batch_first=True, padding_value=-1)

        return (
            x.to(args.device, dtype=torch.float),
            y_poi.to(args.device, dtype=torch.long),
            y_time.to(args.device, dtype=torch.float),
            y_cat.to(args.device, dtype=torch.long),
            batch_input_seqs,
            batch_seq_lens,
        )


    def adjust_pred_prob_by_graph(y_pred_poi, batch_input_seqs, batch_seq_lens):
        """
        Add graph attention scores to POI logits.
        This replaces the previous version that depended on outer-loop variables.
        """
        attn_map = node_attn_model(X, A)
        y_pred_poi_adjusted = y_pred_poi.clone()

        for i, seq in enumerate(batch_input_seqs):
            for j in range(min(len(seq), y_pred_poi.size(1))):
                y_pred_poi_adjusted[i, j, :] += attn_map[seq[j], :]

        return y_pred_poi_adjusted


    def compute_batch_metrics(y_poi, y_pred_poi_adjusted, batch_seq_lens):
        """Compute Top-K, NDCG, mAP and MRR for one batch."""
        batch_label_pois = y_poi.detach().cpu().numpy()
        batch_pred_pois = y_pred_poi_adjusted.detach().cpu().numpy()

        scores = {
            "top1": 0.0, "top5": 0.0, "top10": 0.0, "top20": 0.0,
            "NDCG1": 0.0, "NDCG5": 0.0, "NDCG10": 0.0, "NDCG20": 0.0,
            "mAP20": 0.0, "MRR": 0.0,
        }

        for label_pois, pred_pois, seq_len in zip(batch_label_pois, batch_pred_pois, batch_seq_lens):
            label_pois = label_pois[:seq_len]
            pred_pois = pred_pois[:seq_len, :]

            scores["top1"] += top_k_acc_last_timestep(label_pois, pred_pois, k=1)
            scores["top5"] += top_k_acc_last_timestep(label_pois, pred_pois, k=5)
            scores["top10"] += top_k_acc_last_timestep(label_pois, pred_pois, k=10)
            scores["top20"] += top_k_acc_last_timestep(label_pois, pred_pois, k=20)

            scores["NDCG1"] += ndcg_at_k(label_pois, pred_pois, k=1)
            scores["NDCG5"] += ndcg_at_k(label_pois, pred_pois, k=5)
            scores["NDCG10"] += ndcg_at_k(label_pois, pred_pois, k=10)
            scores["NDCG20"] += ndcg_at_k(label_pois, pred_pois, k=20)

            scores["mAP20"] += mAP_metric_last_timestep(label_pois, pred_pois, k=20)
            scores["MRR"] += MRR_metric_last_timestep(label_pois, pred_pois)

        batch_size = max(len(batch_label_pois), 1)
        return {k: v / batch_size for k, v in scores.items()}


    def compute_loss(y_pred_poi_adjusted, y_pred_time, y_pred_cat, y_poi, y_time, y_cat):
        """Multi-task uncertainty-weighted loss."""
        loss_poi = criterion_poi(y_pred_poi_adjusted.transpose(1, 2), y_poi)
        loss_cat = criterion_cat(y_pred_cat.transpose(1, 2), y_cat)
        loss_time = criterion_time(y_pred_time, y_time)

        loss = (
            loss_poi / (2 * torch.exp(log_vars[0])) + 0.5 * log_vars[0]
            + loss_cat / (2 * torch.exp(log_vars[1])) + 0.5 * log_vars[1]
            + loss_time / (2 * torch.exp(log_vars[2])) + 0.5 * log_vars[2]
        )

        return loss, loss_poi, loss_time, loss_cat


    def run_one_epoch(loader, epoch, split="train"):
        """
        Shared loop for train and validation.
        This removes the previous highly duplicated train/val code.
        """
        train_flag = split == "train"
        set_model_mode(train_flag)

        batch_metrics = []

        for batch_idx, batch in enumerate(loader):
            src_mask = seq_model.generate_square_subsequent_mask(len(batch)).to(args.device)

            with torch.set_grad_enabled(train_flag):
                poi_embeddings = poi_embed_model(X, A)
                geo_embeddings = geo_gcn_model(edge_index, dist_weight)

                x, y_poi, y_time, y_cat, batch_input_seqs, batch_seq_lens = prepare_batch(
                    batch,
                    poi_embeddings,
                    geo_embeddings,
                )

                y_pred_poi, y_pred_time, y_pred_cat = seq_model(x, src_mask)

                y_pred_poi_adjusted = adjust_pred_prob_by_graph(
                    y_pred_poi,
                    batch_input_seqs,
                    batch_seq_lens,
                )

                if args.use_short_prior:
                    short_prior = build_short_context_prior(
                        batch_input_seqs,
                        y_pred_poi_adjusted.size(1),
                    )
                    y_pred_poi_adjusted = y_pred_poi_adjusted + args.prior_weight * short_prior

                loss, loss_poi, loss_time, loss_cat = compute_loss(
                    y_pred_poi_adjusted,
                    y_pred_time,
                    y_pred_cat,
                    y_poi,
                    y_time,
                    y_cat,
                )

                if train_flag:
                    optimizer.zero_grad()
                    loss.backward()

                    if getattr(args, "grad_clip", 0) and args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for model in models for p in model.parameters()],
                            max_norm=args.grad_clip,
                        )

                    optimizer.step()

            metric = compute_batch_metrics(y_poi, y_pred_poi_adjusted, batch_seq_lens)
            metric.update({
                "loss": float(loss.item()),
                "poi_loss": float(loss_poi.item()),
                "time_loss": float(loss_time.item()),
                "cat_loss": float(loss_cat.item()),
            })
            batch_metrics.append(metric)

            log_interval = args.batch * (5 if train_flag else 2)
            if batch_idx % log_interval == 0:
                logging.info(
                    f"{split.capitalize()} | epoch={epoch + 1}, batch={batch_idx}, "
                    f"loss={metric['loss']:.4f}, poi_loss={metric['poi_loss']:.4f}, "
                    f"top1={metric['top1']:.4f}, top10={metric['top10']:.4f}, top20={metric['top20']:.4f}"
                )

        return mean_dict(batch_metrics)


    def save_best_embeddings():
        """Save embeddings at the best validation epoch."""
        embeddings_save_dir = os.path.join(args.save_dir, "embeddings")
        os.makedirs(embeddings_save_dir, exist_ok=True)

        np.save(
            os.path.join(embeddings_save_dir, "saved_poi_embeddings"),
            poi_embed_model(X, A).detach().cpu().numpy(),
        )

        user_embeddings = []
        for user_idx in range(len(user_id2idx_dict)):
            user_tensor = torch.LongTensor([user_idx]).to(args.device)
            user_embeddings.append(user_embed_model(user_tensor).detach().cpu().numpy().flatten())
        np.save(os.path.join(embeddings_save_dir, "saved_user_embeddings"), np.array(user_embeddings))

        cat_embeddings = []
        for cat_idx in range(len(cat_id2idx_dict)):
            cat_tensor = torch.LongTensor([cat_idx]).to(args.device)
            cat_embeddings.append(cat_embed_model(cat_tensor).detach().cpu().numpy().flatten())
        np.save(os.path.join(embeddings_save_dir, "saved_cat_embeddings"), np.array(cat_embeddings))

        time_embeddings = []
        for time_idx in range(args.time_units):
            time_tensor = torch.FloatTensor([time_idx]).to(args.device)
            time_embeddings.append(time_embed_model(time_tensor).detach().cpu().numpy().flatten())
        np.save(os.path.join(embeddings_save_dir, "saved_time_embeddings"), np.array(time_embeddings))


    def save_best_checkpoint(epoch, train_m, val_m, weights):
        """Save model checkpoint for the current best validation score."""
        model_save_dir = os.path.join(args.save_dir, "checkpoints")
        os.makedirs(model_save_dir, exist_ok=True)

        state_dict = {
            "epoch": epoch,
            "poi_embed_state_dict": poi_embed_model.state_dict(),
            "node_attn_state_dict": node_attn_model.state_dict(),
            "user_embed_state_dict": user_embed_model.state_dict(),
            "time_embed_state_dict": time_embed_model.state_dict(),
            "cat_embed_state_dict": cat_embed_model.state_dict(),
            "embed_fuse1_state_dict": embed_fuse_model1.state_dict(),
            "embed_fuse2_state_dict": embed_fuse_model2.state_dict(),
            "embed_fuse3_state_dict": embed_fuse_model3.state_dict(),
            "geo_gcn_state_dict": geo_gcn_model.state_dict(),
            "seq_model_state_dict": seq_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "user_id2idx_dict": user_id2idx_dict,
            "poi_id2idx_dict": poi_id2idx_dict,
            "cat_id2idx_dict": cat_id2idx_dict,
            "poi_idx2cat_idx_dict": poi_idx2cat_idx_dict,
            "node_attn_map": node_attn_model(X, A),
            "args": args,
            "epoch_train_metrics": train_m,
            "epoch_val_metrics": {
                **val_m,
                "weight_poi": weights[0],
                "weight_cat": weights[1],
                "weight_time": weights[2],
            },
        }

        torch.save(state_dict, os.path.join(model_save_dir, "best_epoch.state.pt"))
        with open(os.path.join(model_save_dir, "best_epoch.txt"), "w", encoding="utf-8") as f:
            print(state_dict["epoch_val_metrics"], file=f)

    # ====================== Epoch loop ======================
    for epoch in range(args.epochs):
        logging.info(f"Epoch {epoch + 1}/{args.epochs} started")

        # Training
        train_metrics = run_one_epoch(
            train_loader,
            epoch,
            split="train"
        )

        # Validation
        with torch.no_grad():
            val_metrics = run_one_epoch(
                val_loader,
                epoch,
                split="val"
            )

        append_history("train", train_metrics)
        append_history("val", val_metrics)

        # Multi-task uncertainty weights
        current_lv = log_vars.detach().cpu()
        weights = (
            (1.0 / (2.0 * torch.exp(current_lv[0]))).item(),
            (1.0 / (2.0 * torch.exp(current_lv[1]))).item(),
            (1.0 / (2.0 * torch.exp(current_lv[2]))).item(),
        )

        monitor_loss = val_metrics["loss"]
        monitor_score = val_metrics["top1"] * 4 + val_metrics["top20"]

        lr_scheduler.step(monitor_loss)

        best_score_for_log = max(max_val_score, monitor_score)

        logging.info(
            format_epoch_log(
                epoch,
                train_metrics,
                val_metrics,
                weights,
                best_score_for_log,
            )
        )

        if monitor_score >= max_val_score:
            max_val_score = monitor_score

            if args.save_embeds:
                save_best_embeddings()

            if args.save_weights:
                save_best_checkpoint(
                    epoch,
                    train_metrics,
                    val_metrics,
                    weights
                )

        save_metric_history()

if __name__ == '__main__':
    args = parameter_parser()
    args.feature1 = 'checkin_cnt'
    args.feature2 = 'poi_catid'
    args.feature3 = 'latitude'
    args.feature4 = 'longitude'
    args.feature5 = 'user_id'
    args.feature6 = 'poi_count'
    train(args)