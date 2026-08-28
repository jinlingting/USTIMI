import numpy as np
import pandas as pd


def load_POI_POI_graph_adj_mtx(path):
    """A.shape: (num_node, num_node), edge from row_index to col_index with weight"""
    P_A = np.loadtxt(path, delimiter=',')
    return P_A


def load_POI_POI_node_features(path, feature1='checkin_cnt', feature2='poi_catid_code',
                             feature3='latitude', feature4='longitude'):
    """X.shape: (num_node, 4), four features: checkin cnt, poi cat, latitude, longitude"""
    df = pd.read_csv(path, encoding='ISO-8859-1')
    rlt_df = df[[feature1, feature2, feature3, feature4]]
    P_X = rlt_df.to_numpy()

    return P_X

def load_User_User_graph_adj_mtx(path):
    """A.shape: (num_node, num_node), edge from row_index to col_index with weight"""
    U_A = np.loadtxt(path, delimiter=',')
    return U_A

def load_user_user_graph_node_features(path, feature5='user_id',feature6='poi_count'):
    """X.shape: (num_node, 4), four features: checkin cnt, poi cat, latitude, longitude"""
    df = pd.read_csv(path)
    rlt_df = df[[feature5,feature6]]
    U_X = rlt_df.to_numpy()

    return U_X