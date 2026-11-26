import numpy as np
import random

import torch
import torch.nn as nn
from tqdm import tqdm
from models.model_utils import toseq, get_constraint_mask
from models.loss_fn import cal_id_acc, check_rn_dis_loss, cal_id_acc_train
from models.trajectory_graph import build_graph,search_road_index

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('multi_task device', device)


def init_weights(self):
    """
    Here we reproduce Keras default initialization weights for consistency with Keras version
    Reference: https://github.com/vonfeng/DeepMove/blob/master/codes/model.py
    """
    ih = (param.data for name, param in self.named_parameters() if 'weight_ih' in name)
    hh = (param.data for name, param in self.named_parameters() if 'weight_hh' in name)
    b = (param.data for name, param in self.named_parameters() if 'bias' in name)

    for t in ih:
        nn.init.xavier_uniform_(t)
    for t in hh:
        nn.init.orthogonal_(t)
    for t in b:
        nn.init.constant_(t, 0)

def next_batch(eids, rates):
    length = len(eids)
    for i in range(length):
        yield eids[i], rates[i]
def train(model, spatial_A_trans, SE, all_eids, all_rates, optimizer, log_vars, parameters, diffusion_hyperparams):
    model.train()  # not necessary to have this line but it's safe to use model.train() to train model

    criterion_reg = nn.MSELoss()
    criterion_ce = nn.NLLLoss()
    criterion_ce1 = nn.NLLLoss()
    epoch_ttl_loss = 0
    epoch_const_loss = 0
    epoch_diff_loss = 0
    epoch_x0_loss = 0
    # Change for Diff-RNTraj (NYC): L3 version and settings (models/diff_util.py), and two logged shares
    spatial = {k: parameters[k] for k in ('spatial_loss', 'spatial_weight', 'spatial_topk', 'spatial_tau') if k in parameters}
    epoch_invalid = 0
    epoch_same_road = 0

    all_length = []
    shuffle_all_eids, shuffle_all_rates = {}, {}
    all_batch_id, all_batch_rate = [],[]
    for k, eids_group in all_eids.items():
        all_length.append(k)
        traj_num = len(eids_group) // parameters.batch_size
        for i in range(traj_num):
            all_batch_id.append(all_eids[k][i*parameters.batch_size:(i+1)*parameters.batch_size])
            all_batch_rate.append(all_rates[k][i*parameters.batch_size:(i+1)*parameters.batch_size])
        if traj_num * parameters.batch_size != len(eids_group):
            all_batch_id.append(all_eids[k][traj_num*parameters.batch_size:])
            all_batch_rate.append(all_rates[k][traj_num*parameters.batch_size:])
    
    # 打乱数据
    zipped = zip(all_batch_id, all_batch_rate)
    zipped_list = list(zipped)
    random.shuffle(zipped_list)
    all_batch_id, all_batch_rate = zip(*zipped_list)

    SE = SE.to(device)
    
    cnt = 0
    for ids, rates in next_batch(all_batch_id, all_batch_rate):
        cnt += 1
        import time
        
        src_eid_seqs = torch.tensor(ids).long().to(device)
        src_rate_seqs = torch.tensor(rates).to(device)
        src_rate_seqs = 2 * src_rate_seqs - 1
        
        # spatial_A_trans = torch.tensor(spatial_A_trans, dtype=torch.float).to(device)
        # Change for Diff-RNTraj (NYC): edge keys must stay int64 (float32 would corrupt them)
        spatial_A_trans = torch.as_tensor(spatial_A_trans, dtype=torch.long).to(device)
        curr_time = time.time()
        optimizer.zero_grad()
        # diff_loss, const_loss, x0_loss = model(spatial_A_trans, SE, src_eid_seqs, src_rate_seqs)  # T, B, id_size   and    T, B, 1
        # Change for Diff-RNTraj (NYC): const_loss is L3, the authors' count (no gradient) with
        # spatial_loss='original', or spatial_weight * the soft L3 (with a gradient) with 'soft'
        diff_loss, const_loss, x0_loss, stats = model(spatial_A_trans, SE, src_eid_seqs, src_rate_seqs, **spatial)

        ttl_loss = diff_loss + const_loss + x0_loss

        curr_time = time.time()
        ttl_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), parameters.clip)  # log_vars are not necessary to clip
        optimizer.step()
        
        epoch_ttl_loss += ttl_loss.item()
        epoch_const_loss += const_loss.item()
        epoch_diff_loss += diff_loss.item()
        epoch_x0_loss += x0_loss.item()
        epoch_invalid += stats['invalid']
        epoch_same_road += stats['same_road']

    # return log_vars, epoch_ttl_loss / cnt, epoch_const_loss / cnt, epoch_diff_loss / cnt, epoch_x0_loss / cnt
    return log_vars, epoch_ttl_loss / cnt, epoch_const_loss / cnt, epoch_diff_loss / cnt, epoch_x0_loss / cnt, \
        epoch_invalid / cnt, epoch_same_road / cnt


def generate_data(model, spatial_A_trans, rn_dict, parameters, SE):
    model.eval()  
    SE = SE.to(device)
    # spatial_A_trans = torch.tensor(spatial_A_trans, dtype=torch.float).to(device)
    # Change for Diff-RNTraj (NYC): edge keys must stay int64 (float32 would corrupt them)
    spatial_A_trans = torch.as_tensor(spatial_A_trans, dtype=torch.long).to(device)
    if parameters.dataset == "Chengdu":
        length2num = np.load("/data/WeiTongLong/data/traj_gen/A_new_dataset/Chengdu/gen_all/length_distri.npy")
        start_length, end_length = 20, 60
    if parameters.dataset == "Porto":
        length2num = np.load("/data/WeiTongLong/data/traj_gen/A_new_dataset/Porto/gen_all/length_distri.npy")
        start_length, end_length = 20, 100
    # Change for Diff-RNTraj (NYC): NYC length distribution (trajectories of 20-100 roads, from the converter)
    if parameters.dataset == "NYC":
        # Change for Diff-RNTraj (NYC): generate as many trajectories per length as gen_train/ has
        # length2num = np.load("./data/NYC/gen_test/length_distri.npy")
        # Change for Diff-RNTraj (NYC): as many trajectories per length as <data_dir>/<lengths>/ has
        # (generate_data.py --lengths: gen_test, the default, or gen_train)
        length2num = np.load(parameters.length_file)
        start_length, end_length = 20, 100
    # batchsize=1
    traj_all_num = int(length2num.sum())
    # batchsize=1
    with torch.no_grad():  # this line can help speed up evaluation
        for i in tqdm(range(start_length, end_length+1)):
            curr_length =i
            # Change for Diff-RNTraj (NYC): skip lengths with no trajectories (an empty batch crashes the decoder)
            if length2num[i] == 0:
                continue
            # curr_batch = int(length2num[i] / length2num.sum() * traj_all_num)
            
            # Change for Diff-RNTraj (NYC): round instead of truncate; int() lost one trajectory at
            # some lengths (e.g. 1752.9999 -> 1752), so the counts no longer matched the real data.
            curr_batch = int(round(length2num[i] / length2num.sum() * traj_all_num))

            while True:
                if curr_batch > 256: 
                    _curr_batch = 256
                else:
                    _curr_batch = curr_batch
                # ids, rates = model.generate_data(spatial_A_trans, SE, _curr_batch, curr_length, parameters.pre_trained_dim)
                # Change for Diff-RNTraj (NYC): road decoding (generate_data.py --decode)
                ids, rates = model.generate_data(spatial_A_trans, SE, _curr_batch, curr_length, parameters.pre_trained_dim,
                                                 parameters.get('decode', 'argmax'), parameters.get('decode_topk', 8),
                                                 parameters.get('decode_tau', 0.1), parameters.get('decode_penalty', 1e3))
                rates[rates>1]=1
                rates[rates<-1]=-1
                rates = (rates + 1) / 2
                output_seqs = toseq(rn_dict, ids,rates, parameters, save_txt_num = i)
                curr_batch = curr_batch - _curr_batch
                if curr_batch <= 0: break
                # exit()
                # Change for Diff-RNTraj (NYC): leftover debug exit() commented out. It quit the whole
                # program after the first batch of any length needing more than 256 trajectories.
            # print(output_seqs)
        # exit()
    # Change for Diff-RNTraj (NYC): how often graph decoding had to keep a move that is not a UTGraph edge
    stats = getattr(model, 'decode_stats', None)
    if stats and stats['moves']:
        print('graph decoding: {:,} of {:,} moves kept although not UTGraph edges ({:.2%}; no valid path among '
              'the candidates)'.format(stats['invalid_kept'], stats['moves'], stats['invalid_kept'] / stats['moves']))

