import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from torch.nn import Parameter
from torch.utils.data import Dataset
from tqdm import tqdm
import pandas as pd

# from torch_geometric.utils import degree

def degree(edge_index, num_nodes=None):
    row = edge_index[0]
    row = row.view(-1).long()
    if num_nodes is None:
        num_nodes = int(row.max().item()) + 1
    return torch.bincount(row, minlength=num_nodes).float()


class NodeAttnMap(nn.Module):
    def __init__(self, in_features, nhid, use_mask=False):
        super(NodeAttnMap, self).__init__()
        self.use_mask = use_mask
        self.out_features = nhid
        self.W = nn.Parameter(torch.empty(size=(in_features, nhid)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2 * nhid, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(0.2)

    def forward(self, X, A):
        Wh = torch.mm(X, self.W)

        e = self._prepare_attentional_mechanism_input(Wh)

        if self.use_mask:
            e = torch.where(A > 0, e, torch.zeros_like(e))  # mask

        A = A + 1  # shift from 0-1 to 1-2
        e = e * A

        return e

    def _prepare_attentional_mechanism_input(self, Wh):
        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])
        Wh2 = torch.matmul(Wh, self.a[self.out_features:, :])
        e = Wh1 + Wh2.T
        return self.leakyrelu(e)



class UserEmbeddings(nn.Module):
    def __init__(self, num_users, embedding_dim):
        super(UserEmbeddings, self).__init__()

        self.user_embedding = nn.Embedding(
            num_embeddings=num_users,
            embedding_dim=embedding_dim,
        )

    def forward(self, user_idx):
        embed = self.user_embedding(user_idx)
        return embed


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphConvolution, self).__init__()

        # in_features = in_features.item() if isinstance(in_features, torch.Tensor) else in_features
        # out_features = out_features.item() if isinstance(out_features, torch.Tensor) else out_features

        self.weight = nn.Parameter(torch.empty((in_features, out_features)))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):
        if x.device != self.weight.device:
            x = x.to(self.weight.device)
        if adj.device != self.weight.device:
            adj = adj.to(self.weight.device)

        # 邻接矩阵加上自连接
        adj = adj + torch.eye(adj.size(0), device=adj.device)

        # 计算 D_hat
        D_hat = torch.diag(torch.pow(adj.sum(1), -0.5))
        norm_adj = D_hat @ adj @ D_hat

        # 执行矩阵乘法
        out = torch.matmul(norm_adj, x)
        out = torch.matmul(out, self.weight)
        return out

class GraphSAGELayer(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.6, aggregation='mean'):
        super(GraphSAGELayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.aggregation = aggregation

        # 权重参数
        self.W_self = nn.Parameter(torch.zeros(in_features, out_features))
        self.W_neigh = nn.Parameter(torch.zeros(in_features, out_features))

        # 初始化权重
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_self.data, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(self.W_neigh.data, gain=nn.init.calculate_gain('relu'))

    def forward(self, h, adj):
        """
        前向传播函数：应用因果卷积
        h: 节点特征 [N, in_features]
        adj: 邻接矩阵 [N, N]
        """
        # 节点特征线性变换
        h_self = torch.mm(h, self.W_self)  # [N, out_features]

        # 因果化邻接矩阵：使用下三角矩阵，确保信息流向前
        adj_causal = torch.tril(adj)  # 保证因果性，使用下三角邻接矩阵
        h_neigh = torch.mm(adj_causal, h)  # [N, in_features]
        h_neigh = torch.mm(h_neigh, self.W_neigh)  # [N, out_features]

        # 聚合邻居特征和自身特征
        if self.aggregation == 'mean':
            h_combined = (h_self + h_neigh) / 2  # 平均聚合
        elif self.aggregation == 'max':
            h_combined = torch.max(h_self, h_neigh)  # 最大聚合
        else:
            h_combined = h_self + h_neigh  # 默认加法聚合

        # 激活函数和dropout
        h_combined = F.relu(h_combined)
        h_combined = F.dropout(h_combined, self.dropout, training=self.training)

        return h_combined

class GraphSAGENet(nn.Module):
    def __init__(self, ninput, nhid, noutput, dropout):
        super(GraphSAGENet, self).__init__()
        self.dropout = dropout
        self.layers = nn.ModuleList()

        # 构建层
        channels = [ninput] + nhid + [noutput]
        for i in range(len(channels) - 1):
            conv_layer =GraphSAGELayer(channels[i], channels[i + 1], dropout=dropout, aggregation='mean')
            self.layers.append(conv_layer)

    def forward(self, x, adj):
        """
        前向传播函数：执行图卷积层的多层堆叠
        x: 输入特征矩阵 [N, in_features]
        adj: 邻接矩阵 [N, N]
        """
        for i, layer in enumerate(self.layers):
            x = layer(x, adj)
            # print(f"Output shape after layer {i}: {x.shape}")
        return x

class CategoryEmbeddings(nn.Module):
    def __init__(self, num_cats, embedding_dim):
        super(CategoryEmbeddings, self).__init__()

        self.cat_embedding = nn.Embedding(
            num_embeddings=num_cats,
            embedding_dim=embedding_dim,
        )

    def forward(self, cat_idx):
        embed = self.cat_embedding(cat_idx)
        return embed

class FuseEmbeddings(nn.Module):
    def __init__(self, input_dim1, input_dim2, output_dim=None):
        super(FuseEmbeddings, self).__init__()
        self.output_dim = output_dim if output_dim else input_dim1 + input_dim2
        self.fuse_embed = nn.Linear(input_dim1 + input_dim2, self.output_dim)

    def forward(self, embed1, embed2):
        if embed1.dim() == 1:
            embed1 = embed1.unsqueeze(0)
        if embed2.dim() == 1:
            embed2 = embed2.unsqueeze(0)

        fused_embed = torch.cat((embed1, embed2), dim=1)
        fused_embed = fused_embed.to(self.fuse_embed.weight.device)
        return self.fuse_embed(fused_embed)

def t2v(tau, f, out_features, w, b, w0, b0, arg=None):
    if arg:
        v1 = f(torch.matmul(tau, w) + b, arg)
    else:
        v1 = f(torch.matmul(tau, w) + b)
    v2 = torch.matmul(tau, w0) + b0
    return torch.cat([v1, v2], 1)


class SineActivation(nn.Module):
    def __init__(self, in_features, out_features):
        super(SineActivation, self).__init__()
        self.out_features = out_features
        self.w0 = nn.parameter.Parameter(torch.randn(in_features, 1))
        self.b0 = nn.parameter.Parameter(torch.randn(in_features, 1))
        self.w = nn.parameter.Parameter(torch.randn(in_features, out_features - 1))
        self.b = nn.parameter.Parameter(torch.randn(in_features, out_features - 1))
        self.f = torch.sin

    def forward(self, tau):
        return t2v(tau, self.f, self.out_features, self.w, self.b, self.w0, self.b0)


class CosineActivation(nn.Module):
    def __init__(self, in_features, out_features):
        super(CosineActivation, self).__init__()
        self.out_features = out_features
        self.w0 = nn.parameter.Parameter(torch.randn(in_features, 1))
        self.b0 = nn.parameter.Parameter(torch.randn(in_features, 1))
        self.w = nn.parameter.Parameter(torch.randn(in_features, out_features - 1))
        self.b = nn.parameter.Parameter(torch.randn(in_features, out_features - 1))
        self.f = torch.cos

    def forward(self, tau):
        return t2v(tau, self.f, self.out_features, self.w, self.b, self.w0, self.b0)


class Time2Vec(nn.Module):
    def __init__(self, activation='sin', out_dim=1):
        super(Time2Vec, self).__init__()
        if activation == "sin":
            self.activation_layer = SineActivation(1, out_dim)
        elif activation == "cos":
            self.activation_layer = CosineActivation(1, out_dim)
        else:
            raise ValueError("Activation must be either 'sin' or 'cos'.")

    def forward(self, x):
        return self.activation_layer(x)


# 定义 Chronos 模型
class ChronosModel(nn.Module):
    def __init__(self, input_dim, out_dim, time_embed_dim):
        super(ChronosModel, self).__init__()
        self.fc = nn.Linear(input_dim, time_embed_dim)  # 确保输入特征数和输出特征数匹配
        self.output_layer = nn.Linear(time_embed_dim, out_dim)

    def forward(self, x):
        x = self.fc(x)
        x = torch.relu(x)
        x = self.output_layer(x)
        return x


# Define the integrated model with Time2Vec and ChronosModel
class IntegratedModel(nn.Module):
    def __init__(self, time2vec_out_dim=16, chronos_input_dim=16, chronos_output_dim=64):
        super(IntegratedModel, self).__init__()
        self.time2vec = Time2Vec(activation='sin', out_dim=time2vec_out_dim)
        self.chronos = ChronosModel(input_dim=chronos_input_dim, out_dim=chronos_output_dim,
                                    time_embed_dim=chronos_output_dim)

    def forward(self, x):
        x = self.time2vec(x)
        x = self.chronos(x)
        return x

class Geo_GCN(nn.Module):
    def __init__(self, in_channels, out_channels, device):
        super(Geo_GCN, self).__init__()
        self.W0 = nn.Linear(in_channels, out_channels, bias=False).to(device)
        self.W1 = nn.Linear(in_channels, out_channels, bias=False).to(device)

        for w in self.modules():
            if isinstance(w, nn.Linear):
                nn.init.xavier_uniform_(w.weight)

    def forward(self, x, edge_index, dist_weight):
        row, col = edge_index

        if (row >= x.size(0)).any() or (col >= x.size(0)).any():
            raise ValueError(f"Edge indices out of bounds: max node {x.size(0)-1}")

        dist_weight = dist_weight.view(-1)
        if dist_weight.size(0) != row.size(0):
            raise ValueError(f"dist_weight length ({dist_weight.size(0)}) != num_edges ({row.size(0)})")
        deg = degree(col, x.size(0)).to(x.dtype)                  # [N]
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]             # [E]

        weight = dist_weight * norm                               # [E]
        dist_adj = torch.sparse_coo_tensor(
            edge_index,
            weight,
            size=(x.size(0), x.size(0)),
            dtype=x.dtype,
            device=x.device
        )

        side_embed = torch.sparse.mm(dist_adj, x)                 # [N, F]
        bi_embed   = x * side_embed                               # [N, F]

        return self.W0(side_embed) + self.W1(bi_embed)            # [N, out_channels]


class GeographicalGCNTrainer(nn.Module):
    def __init__(self, n_poi, embed_dim, edge_index, dist_vec, gcn_num, device):
        super(GeographicalGCNTrainer, self).__init__()
        self.n_poi      = n_poi
        self.embed_dim  = embed_dim
        self.gcn_num    = gcn_num
        self.device     = device
        self.edge_index = edge_index       # [2, E]

        if dist_vec is not None:
            assert len(dist_vec) == n_poi

        self.dist_vec = torch.Tensor(dist_vec).to(device) if dist_vec is not None else None

        # POI embedding
        self.poi_embed = nn.Parameter(torch.empty(n_poi, embed_dim), requires_grad=True)
        nn.init.xavier_normal_(self.poi_embed)

        # GCN 层
        self.geo_conv = nn.ModuleList([
            Geo_GCN(embed_dim, embed_dim, device)
            for _ in range(gcn_num)
        ])

        self.geo_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, edge_index, dist_weight=None):
        if dist_weight is None and self.dist_vec is not None:
            node_w = torch.exp(-(self.dist_vec[:self.n_poi] ** 2))  # [N]
            row, col = edge_index
            dist_weight = (node_w[row] + node_w[col]) / 2          # [E]

        geo_feat = self.poi_embed  # [N, F]
        for conv in self.geo_conv:
            geo_feat = conv(geo_feat, edge_index, dist_weight)
            geo_feat = F.leaky_relu(geo_feat)
            geo_feat = F.normalize(geo_feat, dim=-1)

        return self.geo_proj(geo_feat)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=2048):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = int(d_model)

        max_len = int(max_len)

        pe = self._build_pe(max_len, self.d_model)
        self.register_buffer("pe", pe)

    def _build_pe(self, max_len, d_model):
        max_len = int(max_len)
        d_model = int(d_model)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)

        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])

        # shape: [max_len, 1, d_model]
        return pe.unsqueeze(1)

    def forward(self, x):
        """
        x shape:
            [seq_len, batch_size, d_model]
        """
        seq_len = x.size(0)

        if seq_len > self.pe.size(0):
            new_pe = self._build_pe(seq_len, self.d_model).to(x.device)
            self.pe = new_pe

        x = x + self.pe[:seq_len, :]
        return self.dropout(x)

class MambaEncoder(nn.Module):
    def __init__(self, layer, num_layers):
        super(MambaEncoder, self).__init__()
        self.layers = nn.ModuleList([layer for _ in range(num_layers)])

    def forward(self, src, src_mask=None):
        for layer in self.layers:
            src = layer(src, src_mask)
        return src


class MambaLayer(nn.Module):
    def __init__(self, embed_size, nhead, nhid, dropout=0.5):
        super(MambaLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim=embed_size, num_heads=nhead)
        self.linear1 = nn.Linear(embed_size, nhid)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(nhid, embed_size)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.pe = PositionalEncoding(embed_size)

    def forward(self, x, src_mask=None):
        x = x.permute(1, 0, 2)
        x = x + self.pe(x)

        attn_output, _ = self.self_attn(x, x, x, attn_mask=src_mask)
        attn_output = attn_output.permute(1, 0, 2)

        x_residual = x.permute(1, 0, 2)
        if attn_output.size(1) != x_residual.size(1):
            raise ValueError(f"Shape mismatch: x {x_residual.size()} vs attn_output {attn_output.size()}")

        x = self.norm1(attn_output + x_residual)
        feedforward_output = self.linear2(self.dropout(torch.relu(self.linear1(x))))
        return self.norm2(x + feedforward_output)


class DualMambaTransformer(nn.Module):
    def __init__(self, num_poi, num_cat, embed_size, nhead, nhid, nlayers, dropout=0.5):
        super(DualMambaTransformer ,self).__init__()
        self.pos_encoder = PositionalEncoding(embed_size, dropout)
        encoder_layers = MambaLayer(embed_size, nhead, nhid, dropout)
        self.mamba_encoder = MambaEncoder(encoder_layers, nlayers)

        self.embed_size = embed_size
        self.decoder_poi = nn.Linear(embed_size, num_poi)
        self.decoder_time = nn.Linear(embed_size, 1)
        self.decoder_cat = nn.Linear(embed_size, num_cat)
        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.decoder_poi.bias.data.zero_()
        self.decoder_poi.weight.data.uniform_(-initrange, initrange)

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src, src_mask=None):
        src = src.squeeze(2)
        batch_size, seq_len, embed_size = src.size()
        src = src * math.sqrt(self.embed_size)
        src = self.pos_encoder(src)

        if src_mask is None or src_mask.size(0) != seq_len:
            src_mask = self.generate_square_subsequent_mask(seq_len).to(src.device)

        src_mask = src_mask[:seq_len, :seq_len]

        x = self.mamba_encoder(src, src_mask)
        out_poi = self.decoder_poi(x)
        out_time = self.decoder_time(x)
        out_cat = self.decoder_cat(x)
        return out_poi, out_time, out_cat






