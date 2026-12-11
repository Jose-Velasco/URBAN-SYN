import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random
from copy import deepcopy
import copy
from models.diff_module import diff_CSDI
from models.diff_util import diff_forward_x0_constraint, cal_x0_from_noise_ddpm
# Connectivity experiment change: graph decoding (generate_data.py --decode graph)
from models.diff_util import graph_decode

class Diff_RNTraj(nn.Module):
    def __init__(self, diff_model, diffusion_hyperparams):
        super(Diff_RNTraj, self).__init__()
        self.diff_model = diff_model
        self.diffusion_param = diffusion_hyperparams
        
    def forward(self, spatial_A_trans, SE, src_eid_seqs, src_rate_seqs, **spatial):
        """
        spatial_A_trans: UTGraph
        SE: pre-trained road segment representation
        src_eid_seqs: road segment sequence of RNTraj
        src_rate_seqs: moving rate of RNTraj
        Connectivity experiment change: spatial = the L3 settings (spatial_loss, spatial_weight, spatial_topk,
        spatial_tau; models/diff_util.py); also returns the transition stats.
        """
        batchsize, max_src_len = src_eid_seqs.shape

        id_embed = SE[src_eid_seqs]  # B, T, d
        input_data = torch.cat((id_embed, src_rate_seqs.unsqueeze(-1)), -1)  # B, T, d+1

        # diff_noise, const_loss, x0_loss = diff_forward_x0_constraint(self.diff_model, input_data, self.diffusion_param, SE, spatial_A_trans)
        diff_noise, const_loss, x0_loss, stats = diff_forward_x0_constraint(self.diff_model, input_data, self.diffusion_param, SE, spatial_A_trans, **spatial)

        return diff_noise, const_loss, x0_loss, stats

    # def generate_data(self, spatial_A_trans, SE, batchsize, length, pre_dim):
    # Connectivity experiment change: decode = 'argmax' (the original) or 'graph' (Viterbi, models/diff_util.py)
    def generate_data(self, spatial_A_trans, SE, batchsize, length, pre_dim, decode='argmax',
                      decode_topk=8, decode_tau=0.1, decode_penalty=1e3):
        
        """Ggenerate data"""
        
        x0 = cal_x0_from_noise_ddpm(self.diff_model, self.diffusion_param, batchsize, length, pre_dim + 1)  # B, T, 65
        x0_road = x0[:,:,:pre_dim]  # B, T, 64
        B, T, F = x0_road.shape

        # Connectivity experiment change: graph decoding; counts the invalid moves it had to keep in self.decode_stats
        if decode == 'graph':
            roads, kept = graph_decode(x0_road, SE, spatial_A_trans, decode_topk, decode_tau, decode_penalty)
            stats = getattr(self, 'decode_stats', {'moves': 0, 'invalid_kept': 0})
            stats['moves'] += B * (T - 1)
            stats['invalid_kept'] += kept
            self.decode_stats = stats
            return roads, x0[:,:,pre_dim]

        x0_road_shape = x0_road.reshape(B*T, F)

        x0_abs = x0_road_shape.norm(dim=1)
        SE_abs = SE.norm(dim=1)
        # sim_matrix = torch.einsum('ik,jk->ij', x0_road_shape, SE) / (torch.einsum('i,j->ij', x0_abs, SE_abs) + 1e-6)
        #
        # sim_matrix = sim_matrix.reshape(B, T, -1)  # B, T, road num    2000 * 20 = 40000 top1->top10
        # sim_matrix = sim_matrix.argmax(-1)
        # Change for Diff-RNTraj (NYC): same cosine similarity and argmax, computed 2,048 points
        # at a time. The full (B*T) x N matrix is ~4 GB for 256 x 100 points and 41,494 roads (and needs
        # ~3 copies), which ran out of memory on a 12 GB P100.
        best = []
        for start in range(0, x0_road_shape.shape[0], 2048):
            x_part, x_abs_part = x0_road_shape[start:start + 2048], x0_abs[start:start + 2048]
            sim = torch.einsum('ik,jk->ij', x_part, SE) / (torch.einsum('i,j->ij', x_abs_part, SE_abs) + 1e-6)
            best.append(sim.argmax(-1))
        sim_matrix = torch.cat(best).reshape(B, T)
        
        rates = x0[:,:,pre_dim]

        return sim_matrix, rates
