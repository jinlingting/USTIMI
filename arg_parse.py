"""Parsing the parameters."""
import argparse

import torch

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')


def parameter_parser():
    parser = argparse.ArgumentParser(description="Run U_PGCN_Mb.")
    parser.add_argument('--seed',
                        type=int,
                        default=42,
                        help='Random seed')
    parser.add_argument('--device',
                        type=str,
                        default=device,
                        help='')
    parser.add_argument('--data',
                        type=str,
                        # default='dataset/tky',
                        default='dataset/SH',
                        # default='dataset/NYC',
                        help='Graph adjacent path')
    # Data
    parser.add_argument('--data-POI-adj-mtx',
                        type=str,
                        # default='dataset/tky/graph_A.csv',
                        default='dataset/SH/graph_A.csv',
                        # default='dataset/NYC/graph_A.csv',
                        help='Graph adjacent path')
    parser.add_argument('--data-POI-node-feats',
                        type=str,
                        # default='dataset/tky/graph_X.csv',
                        # default='dataset/NYC/graph_X.csv',
                        default='dataset/SH/graph_X.csv',
                        help='Graph node features path')
    parser.add_argument('--num-layers',
                        type=int,
                        default=2,
                        help='number of layers')
    parser.add_argument('--data-train',
                        type=str,
                        # default='dataset/tky/TKY_train.csv',
                        # default='dataset/NYC/NYC_train.csv',
                        default='dataset/SH/SH_train.csv',
                        help='Training data path')
    parser.add_argument('--data-val',
                        type=str,
                        # default='dataset/tky/TKY_val.csv',
                        # default='dataset/NYC/NYC_val.csv',
                        default='dataset/SH/SH_val.csv',
                        help='Validation data path')
    parser.add_argument('--short-traj-thres',
                        type=int,
                        default=2,
                        help='Remove over-short trajectory')
    parser.add_argument('--time-units',
                        type=int,
                        default=48,
                        help='Time unit is 0.5 hour, 24/0.5=48')
    parser.add_argument('--time-feature',
                        type=str,
                        default='norm_in_day_time',
                        help='The name of time feature in the data')

    # Model hyper-parameters
    parser.add_argument('--poi-embed-dim',
                        type=int,
                        default=128,
                        help='POI embedding dimensions')
    parser.add_argument('--user-embed-dim',
                        type=int,
                        default=128,
                        help='User embedding dimensions')
    parser.add_argument('--gcn-dropout',
                        type=float,
                        default=0.3,
                        help='Dropout rate for gcn')
    parser.add_argument(
        '--gcn-nhid',
        nargs='+',
        type=int,
        default=[32, 64],
        help='List of hidden dims for each GCN layer'
    )
    parser.add_argument('--Mamba-nhid',
                        type=int,
                        default=1024,
                        # default=128,
                        help='Hid dim in MambaEncoder')
    parser.add_argument('--Mamba-nlayers',
                        type=int,
                        # default=6,
                        default=2,
                        help='Num of MambaLayer')
    parser.add_argument('--Mamba-nhead',
                        type=int,
                        default=4,
                        # default=8,
                        help='Num of heads in multiheadattention')
    parser.add_argument('--Mamba-dropout',
                        type=float,
                        # default=0.2,
                        default=0.3,
                        help='Dropout rate for Mamba')
    parser.add_argument('--time-embed-dim',
                        type=int,
                        default=64,
                        help='Time embedding dimensions')
    parser.add_argument('--cat-embed-dim',
                        type=int,
                        default=64,
                        help='Category embedding dimensions')
    parser.add_argument('--geo-embed-dim',
                        type=int,
                        default=128,
                        help='Geo embedding dimensions')
    parser.add_argument('--time-loss-weight',
                        type=int,
                        default=10,
                        help='Scale factor for the time loss term')
    parser.add_argument('--node-attn-nhid',
                        type=int,
                        default=128,
                        help='Node attn map hidden dimensions')

    # Training hyper-parameters
    parser.add_argument('--batch',
                        type=int,
                        default=20,
                        help='Batch size.')
    parser.add_argument('--epochs',
                        type=int,
                        default=100,
                        help='Number of epochs to train.')
    parser.add_argument('--lr',
                        type=float,
                        default=0.001,
                        help='Initial learning rate.')
    parser.add_argument('--lr-scheduler-factor',
                        type=float,
                        default=0.1,
                        help='Learning rate scheduler factor')
    parser.add_argument('--weight_decay',
                        type=float,
                        default=5e-4,
                        help='Weight decay (L2 loss on parameters).')


    # Accuracy/optimization switches
    parser.add_argument('--label-smoothing',
                        type=float,
                        default=0.05,
                        help='Label smoothing for POI/category cross entropy.')
    parser.add_argument('--grad-clip',
                        type=float,
                        default=5.0,
                        help='Gradient clipping max norm; set <=0 to disable.')
    parser.add_argument('--short-window',
                        type=int,
                        default=5,
                        help='Short-term trajectory window length for transition-prior reranking.')
    parser.add_argument('--use-short-prior',
                        action='store_true',
                        default=True,
                        help='Use short-term transition/context/repeat prior to adjust POI logits.')
    parser.add_argument('--prior-weight',
                        type=float,
                        default=0.35,
                        help='Weight of the short-term transition prior added to POI logits.')
    parser.add_argument('--repeat-weight',
                        type=float,
                        default=0.10,
                        help='Repeat-visit bonus inside the short-term prior.')
    parser.add_argument('--cat-context-weight',
                        type=float,
                        default=0.10,
                        help='Category-context bonus inside the short-term prior.')
    parser.add_argument('--prior-temperature',
                        type=float,
                        default=1.0,
                        help='Temperature used when converting prior probabilities to logits.')
    parser.add_argument('--geo-edge-path',
                        type=str,
                        # default='dataset/NYC/geo_graph_edge.edgelist',
                        # default='dataset/TKY/geo_graph_edge.edgelist',
                        default='dataset/SH/geo_graph_edge.edgelist',
                        help='Geographical graph edge list path.')
    parser.add_argument('--geo-adj-path',
                        type=str,
                        # default='dataset/NYC/geo_graph_A.csv',
                        # default='dataset/TKY/geo_graph_A.csv',
                        default='dataset/SH/geo_graph_A.csv',
                        help='Geographical graph adjacency/distance matrix path.')
    parser.add_argument('--valid-poi-id-path',
                        type=str,
                        # default='dataset/NYC/valid_poi_ids.txt',
                        # default='dataset/TKY/valid_poi_ids.txt',
                        default='dataset/SH/valid_poi_ids.txt',
                        help='Valid POI id list for geographical graph.')

    # Experiment config
    parser.add_argument('--save-weights',
                        action='store_true',
                        default=True,
                        help='whether save the model')
    parser.add_argument('--save-embeds',
                        action='store_true',
                        default=False,
                        help='whether save the embeddings')
    parser.add_argument('--workers',
                        type=int,
                        default=0,
                        help='Num of workers for dataloader.')
    parser.add_argument('--project',
                        default='runs/train',
                        help='save to project/name')
    parser.add_argument('--name',
                        default='exp',
                        help='save to project/name')
    parser.add_argument('--exist-ok',
                        action='store_true',
                        help='existing project/name ok, do not increment')
    parser.add_argument('--no-cuda',
                        action='store_true',
                        default=False, help='Disables CUDA training.')
    parser.add_argument('--mode',
                        type=str,
                        default='client',
                        help='python console use only')
    parser.add_argument('--port',
                        type=int,
                        default=64973,
                        help='python console use only')

    return parser.parse_args()
