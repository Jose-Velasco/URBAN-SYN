# import nni
# Change for Diff-RNTraj (NYC): nni is never used, so it is not imported (not installed in the container)
import time
from tqdm import tqdm
import logging
import sys
import argparse
import pandas as pd
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "7"
# Change for Diff-RNTraj (NYC): use GPU 0 unless CUDA_VISIBLE_DEVICES is already set (e.g. by SLURM)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import torch
import torch.optim as optim
import numpy as np
from utils.utils import save_json_data, create_dir, load_pkl_data
from common.mbr import MBR
from common.spatial_func import SPoint, distance
from common.road_network import load_rn_shp
from torch.optim.lr_scheduler import StepLR


from utils.datasets import Dataset, collate_fn, LoadData
from models.model_utils import load_rn_dict, load_rid_freqs, get_rid_grid, get_poi_info, get_rn_info
from models.model_utils import get_online_info_dict, epoch_time, AttrDict, get_rid_rnfea_dict
from models.multi_train import init_weights, train, generate_data
from models.model import Diff_RNTraj
from models.diff_module import diff_CSDI
from build_graph import load_graph_adj_mtx, load_graph_node_features
# Change for Diff-RNTraj (NYC): sparse UTGraph loader (replaces graph_A.csv)
from build_graph_nyc import load_graph_edge_keys
import warnings
import json
import pickle
warnings.filterwarnings("ignore", category=UserWarning)

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description='Multi-task Traj Interp')
    parser.add_argument('--dataset', type=str, default='Chengdu',help='data set')
    parser.add_argument('--hid_dim', type=int, default=512, help='hidden dimension')
    parser.add_argument('--epochs', type=int, default=30, help='epochs')
    parser.add_argument('--batch_size', type=int, default=256, help='batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--diff_T', type=int, default=500, help='diffusion step')
    parser.add_argument('--beta_start', type=float, default=0.0001, help='min beta')
    parser.add_argument('--beta_end', type=float, default=0.02, help='max beta')
    parser.add_argument('--pre_trained_dim', type=int, default=64, help='pre-trained dim of the road segment')
    parser.add_argument('--rdcl', type=int, default=10, help='stack layers on the denoise network')
    # Connectivity experiment change: multi_main.py's L3 options, accepted (unused) so both scripts take the same
    # arguments
    parser.add_argument('--spatial_loss', choices=['original', 'soft'], default='original', help='as in multi_main.py (unused here)')
    parser.add_argument('--spatial_weight', type=float, default=1.0, help='as in multi_main.py (unused here)')
    parser.add_argument('--spatial_topk', type=int, default=8, help='as in multi_main.py (unused here)')
    parser.add_argument('--spatial_tau', type=float, default=0.1, help='as in multi_main.py (unused here)')
    # Change for Diff-RNTraj (NYC): data, model and output folders, and whose length distribution to follow
    parser.add_argument('--data_dir', type=str, default=None, help='data folder (default ./data/NYC/ for NYC)')
    parser.add_argument('--run_name', type=str, default=None, help='model folder results/<run_name>/ (default: the dataset name)')
    parser.add_argument('--out_name', type=str, default=None, help='output folder generate_data/<out_name>/ (default: the dataset name)')
    parser.add_argument('--lengths', choices=['gen_test', 'gen_train'], default='gen_test',
                        help="NYC: generate as many trajectories per length as this part of the data has")
    # Connectivity experiment change: road decoding, 'argmax' (the original) or 'graph' (Viterbi, models/diff_util.py)
    parser.add_argument('--decode', choices=['argmax', 'graph'], default='argmax',
                        help="'argmax' = the original (most similar road per point), 'graph' = the most similar "
                             "road sequence that moves only along UTGraph edges (Viterbi)")
    parser.add_argument('--decode_topk', type=int, default=8, help='candidate roads per point for --decode graph')
    parser.add_argument('--decode_tau', type=float, default=0.1, help='softmax temperature (on cosine similarity) for --decode graph')
    parser.add_argument('--decode_penalty', type=float, default=1e3,
                        help='cost of a move that is not a UTGraph edge for --decode graph (0 = argmax)')
    # Connectivity experiment change: warm-up options (unused here) and the road embedding file, which must be the one
    # the model was trained with
    parser.add_argument('--spatial_start', type=int, default=0, help='as in multi_main.py (unused here)')
    parser.add_argument('--spatial_ramp', type=int, default=0, help='as in multi_main.py (unused here)')
    parser.add_argument('--road_embed', type=str, default='road_embed.txt', help="road embedding file in <data_dir>/graph/ (default road_embed.txt; e.g. road_embed_w2.txt from train_road_embed.py --window-size 2 --output-name road_embed_w2.txt)")


    opts = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    args = AttrDict()

    if opts.dataset == 'Porto':
        args_dict = {
            'dataset': opts.dataset,
            # MBR
            'min_lat':41.142,
            'min_lng':-8.652,
            'max_lat':41.174,
            'max_lng':-8.578,
            'grid_size': 50, 

            # model params
            'hid_dim':opts.hid_dim,
            'id_size':13695+1,
            'n_epochs':opts.epochs,
            'batch_size':opts.batch_size,
            'learning_rate':opts.lr,
            'tf_ratio':0.5,
            'clip':1,
            'log_step':1,

            'diff_T': opts.diff_T,
            'beta_start': opts.beta_start,
            'beta_end': opts.beta_end,
            'pre_trained_dim': opts.pre_trained_dim,
            'rdcl': opts.rdcl
        }
    elif opts.dataset == 'Chengdu':
        args_dict = {
            'dataset': opts.dataset,

            # MBR
            'min_lat':30.655,
            'min_lng':104.043,
            'max_lat':30.727,
            'max_lng':104.129,
            'grid_size': 50, 

            # model params
            'hid_dim':opts.hid_dim,
            'id_size':6256+1,
            'n_epochs':opts.epochs,
            'batch_size':opts.batch_size,
            'learning_rate':opts.lr,
            'tf_ratio':0.5,
            'clip':1,
            'log_step':1,

            'diff_T': opts.diff_T,
            'beta_start': opts.beta_start,
            'beta_end': opts.beta_end,
            'pre_trained_dim': opts.pre_trained_dim,
            'rdcl': opts.rdcl
        }
    
    # Change for Diff-RNTraj (NYC): NYC settings, same model params as Porto/Chengdu.
    # MBR = bounding box of every road in data/NYC/extra_file/raw_rn_dict.json (rounded outward;
    # the graph step prints it). id_size = number of model roads (41,493) + 1 for padding;
    # toseq()/rate2gps() use it when writing generated trajectories, so update both after a rebuild.
    elif opts.dataset == 'NYC':
        args_dict = {
            'dataset': opts.dataset,

            # MBR
            'min_lat':40.498,
            'min_lng':-74.297,
            'max_lat':40.942,
            'max_lng':-73.868,
            'grid_size': 50, 

            # model params
            'hid_dim':opts.hid_dim,
            # 'id_size':41493+1,
            # Change for Diff-RNTraj (NYC): number of model roads read from the converted data (+1 padding),
            # so it stays right when the data is rebuilt (e.g. bus/car/taxi only)
            # 'id_size':len(json.load(open('./data/NYC/extra_file/new2raw_rid.json'))) + 1,
            # Change for Diff-RNTraj (NYC): from --data_dir when given
            'id_size':len(json.load(open(os.path.join(opts.data_dir or './data/NYC/', 'extra_file/new2raw_rid.json')))) + 1,
            'n_epochs':opts.epochs,
            'batch_size':opts.batch_size,
            'learning_rate':opts.lr,
            'tf_ratio':0.5,
            'clip':1,
            'log_step':1,

            'diff_T': opts.diff_T,
            'beta_start': opts.beta_start,
            'beta_end': opts.beta_end,
            'pre_trained_dim': opts.pre_trained_dim,
            'rdcl': opts.rdcl
        }
    # End change

    # assert opts.dataset in ['Porto', 'Chengdu'], 'Check dataset name if in [Porto, Chengdu]'
    # Change for Diff-RNTraj (NYC): allow NYC
    assert opts.dataset in ['Porto', 'Chengdu', 'NYC'], 'Check dataset name if in [Porto, Chengdu, NYC]'

    args.update(args_dict)

    print('Preparing data...')
    
    beta = np.linspace(opts.beta_start ** 0.5, opts.beta_end ** 0.5, opts.diff_T) ** 2
    alpha = 1 - beta
    alpha_bar = np.cumprod(alpha)
    alpha = torch.tensor(alpha).float().to("cuda:0")
    alpha_bar = torch.tensor(alpha_bar).float().to("cuda:0")

    diffusion_hyperparams = {}
    diffusion_hyperparams['T'], diffusion_hyperparams['alpha_bar'], diffusion_hyperparams['alpha'] = opts.diff_T,  alpha_bar, alpha
    diffusion_hyperparams['beta'] = beta


    if opts.dataset == 'Porto':
        path_dir = '/data/WeiTongLong/data/traj_gen/A_new_dataset/Porto/'
    elif opts.dataset == 'Chengdu':
        path_dir = '/data/WeiTongLong/data/traj_gen/A_new_dataset/Chengdu/'
    # Change for Diff-RNTraj (NYC): NYC data from fmm_scripts/diffrntraj_version/run_diffrntraj_pipeline.py (run from this folder)
    elif opts.dataset == 'NYC':
        path_dir = './data/NYC/'
    # Change for Diff-RNTraj (NYC): --data_dir replaces the data folder (e.g. ./data/NYC_5s/), and the
    # output folder and length distribution go with the other settings (used by multi_train.generate_data
    # and model_utils.toseq)
    if opts.data_dir:
        path_dir = os.path.join(opts.data_dir, '')
    args.update({'out_name': opts.out_name or opts.dataset,
                 'length_file': path_dir + opts.lengths + '/length_distri.npy'})
    # Connectivity experiment change: road decoding settings (used by multi_train.generate_data)
    args.update({'decode': opts.decode, 'decode_topk': opts.decode_topk, 'decode_tau': opts.decode_tau,
                 'decode_penalty': opts.decode_penalty})
    print('road decoding:', opts.decode, '' if opts.decode == 'argmax' else
          '(top {}, tau {}, penalty {})'.format(opts.decode_topk, opts.decode_tau, opts.decode_penalty))


    extra_info_dir = path_dir + "extra_file/"
    rn_dir = path_dir + "road_network/"
    # UTG_file = path_dir + 'graph/graph_A.csv'
    # Change for Diff-RNTraj (NYC): read the UTGraph from the edge list, not the dense graph_A.csv
    UTG_file = path_dir + 'graph/graph_edge.edgelist'
    # pre_trained_road = path_dir + 'graph/road_embed.txt'
    # Connectivity experiment change: --road_embed picks the file (the one the model was trained with)
    pre_trained_road = path_dir + 'graph/' + opts.road_embed


    # model_save_path = './results/'+opts.dataset + '/'
    # Change for Diff-RNTraj (NYC): results/<run_name>/ (the dataset name by default, as before)
    model_save_path = './results/' + (opts.run_name or opts.dataset) + '/'
    create_dir(model_save_path)

    # spatial embedding
    # spatial_A = load_graph_adj_mtx(UTG_file)
    # spatial_A_trans = np.zeros((spatial_A.shape[0]+1, spatial_A.shape[1]+1)) + 1e-10
    # spatial_A_trans[1:,1:] = spatial_A
    # Change for Diff-RNTraj (NYC): spatial_A_trans is now the sorted int64 edge-key array
    # (see build_graph_nyc.load_graph_edge_keys), not the dense (N+1)x(N+1) matrix.
    spatial_A_trans = load_graph_edge_keys(UTG_file)

    f = open(pre_trained_road, mode = 'r')
    lines = f.readlines()
    temp = lines[0].split(' ')
    N, dims = int(temp[0])+1, int(temp[1])
    SE = np.zeros(shape = (N, dims), dtype = np.float32)
    for line in lines[1 :]:
        temp = line.split(' ')
        index = int(temp[0])
        SE[index+1] = temp[1 :]
    
    SE = torch.from_numpy(SE)

    rn = load_rn_shp(rn_dir, is_directed=True)
    raw_rn_dict = load_rn_dict(extra_info_dir, file_name='raw_rn_dict.json')
    new2raw_rid_dict = load_rid_freqs(extra_info_dir, file_name='new2raw_rid.json')
    raw2new_rid_dict = load_rid_freqs(extra_info_dir, file_name='raw2new_rid.json')
    rn_dict = load_rn_dict(extra_info_dir, file_name='rn_dict.json')

    mbr = MBR(args.min_lat, args.min_lng, args.max_lat, args.max_lng)
    grid_rn_dict, max_xid, max_yid = get_rid_grid(mbr, args.grid_size, rn_dict)
    args_dict['max_xid'] = max_xid
    args_dict['max_yid'] = max_yid
    args.update(args_dict)
    
    diff_model = diff_CSDI(args.hid_dim, args.hid_dim, opts.diff_T, args.hid_dim, args.pre_trained_dim, args.rdcl)
    model = Diff_RNTraj(diff_model, diffusion_hyperparams).to(device)
    model.apply(init_weights)  # learn how to init weights
    
    print('model', str(model))
    

    # model_path = './results/{}/'.format(args.dataset)
    # Change for Diff-RNTraj (NYC): the model of --run_name
    model_path = model_save_path
    model.load_state_dict(torch.load(model_path + 'val-best-model.pt'))
    print('model', model_path + 'val-best-model.pt', '-> generate_data/' + args.out_name + '/, lengths of', args.length_file)
    # Change for Diff-RNTraj (NYC): toseq() appends to generate_data/NYC/<length>.txt, so a second run
    # would add its trajectories to the old ones. Start from an empty folder (NYC only; Porto/Chengdu
    # keep the authors' sample outputs).
    if args.dataset == 'NYC':
        import shutil
        # out_dir = './generate_data/{}/'.format(args.dataset)
        out_dir = './generate_data/{}/'.format(args.out_name)
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
            print('removed old output in', out_dir)
    start_time = time.time()
    generate_data(model, spatial_A_trans, rn_dict, args, SE)