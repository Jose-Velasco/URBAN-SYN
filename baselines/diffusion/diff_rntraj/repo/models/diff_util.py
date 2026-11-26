import os
import numpy as np
import torch
import torch.nn as nn
from collections import Counter
# Change for Diff-RNTraj (NYC): key layout of the sparse UTGraph (see build_graph_nyc.load_graph_edge_keys)
from build_graph_nyc import EDGE_KEY_BASE

def std_normal(size):
    """
    Generate the standard Gaussian variable of a certain size
    """

    return torch.normal(0, 1, size=size).cuda()

# Change for Diff-RNTraj (NYC): spatial validity loss (L3, Eq. 21 of the paper) in two versions.
# 'original': the authors' L3. It takes the most similar road (argmax) at every point and counts the
#   consecutive pairs that are not UTGraph edges. argmax and the edge test have no gradient, so the count
#   is a constant in the loss and the model never learns from it (github.com/wtl52656/Diff-RNTraj/issues/9);
#   training follows L1 + L2 only. Kept unchanged so earlier runs can be reproduced.
# 'soft': L3 with a gradient. Each point gets a softmax over its top-k candidate roads (cosine similarity
#   / tau), and the loss is the expected share of consecutive pairs that are not UTGraph edges, times
#   spatial_weight. As tau -> 0 it becomes the share of invalid argmax pairs, i.e. the paper's L3 / (T-1).
SPATIAL_LOSSES = ('original', 'soft')


def candidate_roads(x0_hat, SE, topk, chunk=4096):
    """No gradient, in chunks (B*T x N doesn't fit for NYC's ~41,500 roads): at every point the most
    similar road by dot product, like the original L3 (for the logged shares), and the top-k roads by
    cosine similarity, padding excluded (the soft L3's candidates)."""
    with torch.no_grad():
        B, T, d = x0_hat.shape
        flat = x0_hat.reshape(B * T, d)
        SE_n = SE / (SE.norm(dim=-1, keepdim=True) + 1e-6)
        best, idx = [], []
        for s in range(0, flat.shape[0], chunk):
            part = flat[s:s + chunk]
            best.append((part @ SE.T).argmax(-1))
            cos = (part / (part.norm(dim=-1, keepdim=True) + 1e-6)) @ SE_n.T
            cos[:, 0] = -float('inf')
            idx.append(cos.topk(topk, dim=-1).indices)
        return torch.cat(best).reshape(B, T), torch.cat(idx).reshape(B, T, topk)


def transition_stats(id_sim, spatial_A_trans):
    """Per consecutive pair of roads: not a UTGraph edge (invalid), and the same road twice."""
    pair_keys = id_sim[:, :-1].long() * EDGE_KEY_BASE + id_sim[:, 1:].long()
    invalid = ~torch.isin(pair_keys, spatial_A_trans)
    same = id_sim[:, :-1] == id_sim[:, 1:]
    return invalid, same


def soft_spatial_loss(x0_hat, SE, spatial_A_trans, idx, tau=0.1):
    """Expected share of consecutive pairs that are not UTGraph edges, with a gradient through x0_hat.

    x0_hat: B, T, d estimated road vectors; SE: N, d road embeddings (row 0 = padding);
    spatial_A_trans: sorted UTGraph edge keys (build_graph_nyc.load_graph_edge_keys);
    idx: B, T, k candidate roads per point (candidate_roads).
    """
    x_n = x0_hat / (x0_hat.norm(dim=-1, keepdim=True) + 1e-6)
    SE_n = SE / (SE.norm(dim=-1, keepdim=True) + 1e-6)
    # the candidates' cosine similarities again, now with a gradient through x0_hat
    sim_k = torch.einsum('btd,btkd->btk', x_n, SE_n[idx])
    p = torch.softmax(sim_k / tau, dim=-1)                                   # B, T, k
    keys = idx[:, :-1, :, None] * EDGE_KEY_BASE + idx[:, 1:, None, :]        # B, T-1, k, k
    edge = torch.isin(keys, spatial_A_trans).to(p.dtype)
    p_valid = torch.einsum('bti,btij,btj->bt', p[:, :-1], edge, p[:, 1:])    # P(pair is an edge)
    return (1 - p_valid).mean()
# End change


# Change for Diff-RNTraj (NYC): graph-constrained road decoding at generation (generate_data.py --decode graph).
# The original turns every generated point into its most similar road on its own (argmax), so nothing stops
# consecutive points from jumping between roads that are not connected. 'graph' picks the whole road sequence
# at once (Viterbi): every point keeps its decode_topk most similar roads, scored by log softmax(cosine / tau),
# and a move from one road to the next costs nothing if it is a UTGraph edge (a transition seen in the training
# trips, the same graph as L3) or stays on the same road, and decode_penalty otherwise. With the large default
# penalty it is the most similar sequence with as few invalid moves as possible (none when a valid path exists
# among the candidates); with decode_penalty 0 it is the same as argmax. Only the road IDs change, not the rates.
DECODES = ('argmax', 'graph')


def graph_decode(x0_road, SE, spatial_A_trans, topk=8, tau=0.1, penalty=1e3, chunk=4096):
    """x0_road: B, T, d generated road vectors; SE: N, d road embeddings (row 0 = padding);
    spatial_A_trans: sorted UTGraph edge keys. Returns (B, T road IDs, number of invalid moves kept)."""
    with torch.no_grad():
        B, T, d = x0_road.shape
        flat = x0_road.reshape(B * T, d)
        SE_n = SE / (SE.norm(dim=-1, keepdim=True) + 1e-6)
        sims, idxs = [], []
        for s in range(0, flat.shape[0], chunk):
            part = flat[s:s + chunk]
            cos = (part / (part.norm(dim=-1, keepdim=True) + 1e-6)) @ SE_n.T
            cos[:, 0] = -float('inf')                                         # never the padding road
            v, i = cos.topk(topk, dim=-1)
            sims.append(v)
            idxs.append(i)
        sim, idx = torch.cat(sims).reshape(B, T, topk), torch.cat(idxs).reshape(B, T, topk)
        emit = torch.log_softmax(sim / tau, dim=-1)                          # B, T, k
        if T == 1:
            return idx[:, :, 0], 0
        prev, nxt = idx[:, :-1, :, None], idx[:, 1:, None, :]              # B, T-1, k, 1 / 1, k
        ok = torch.isin(prev * EDGE_KEY_BASE + nxt, spatial_A_trans) | (prev == nxt)   # B, T-1, k, k
        move = (~ok).to(emit.dtype) * -penalty
        score, back = emit[:, 0], []
        for t in range(T - 1):
            best, arg = (score[:, :, None] + move[:, t]).max(dim=1)          # best previous candidate
            score = best + emit[:, t + 1]
            back.append(arg)
        pos = [score.argmax(-1)]
        for arg in reversed(back):
            pos.append(arg.gather(1, pos[-1][:, None]).squeeze(1))
        pos = torch.stack(pos[::-1], dim=1)                                  # B, T candidate positions
        roads = idx.gather(2, pos[..., None]).squeeze(-1)
        b_idx = torch.arange(B, device=pos.device)[:, None]
        t_idx = torch.arange(T - 1, device=pos.device)[None, :]
        kept = int((~ok[b_idx, t_idx, pos[:, :-1], pos[:, 1:]]).sum().item())   # invalid moves on the path
        return roads, kept
# End change


def diff_forward_x0_constraint(net, x, diffusion_hyperparams, SE, spatial_A_trans,
                               spatial_loss='original', spatial_weight=1.0, spatial_topk=8, spatial_tau=0.1):
    """
    x: vectorized RNTraj
    Change for Diff-RNTraj (NYC): spatial_loss picks the L3 version ('original' or 'soft', see above).
    Returns (L1, L3, L2, stats); stats has the share of consecutive argmax roads that are not UTGraph
    edges ('invalid') and that stay on the same road ('same_road'), logged in both versions.
    """
    assert spatial_loss in SPATIAL_LOSSES, spatial_loss
    _dh = diffusion_hyperparams
    T, Alpha_bar, Alpha = _dh["T"], _dh["alpha_bar"], _dh["alpha"]
    
    # audio = x
    B, C, L = x.shape  # B is batchsize, C=1, L is audio length
    diffusion_steps = torch.randint(T, size=(B,1,1)).cuda()  # randomly sample diffusion steps from 1~T
    diffusion_steps_1 = torch.randint(1, size=(B,1,1)).cuda()  # randomly sample diffusion steps from 1~T
    
    z = std_normal(x.shape)
    z_x1 = std_normal(x.shape)
    
    xt = torch.sqrt(Alpha_bar[diffusion_steps]) * x + torch.sqrt(1-Alpha_bar[diffusion_steps]) * z  # compute x_t from q(x_t|x_0)
    #这里得到的是噪声, loss函数之一
    pred_noise = net(xt, diffusion_steps.view(B,1))  # predict \epsilon according to \epsilon_\theta
    
    noise_func = nn.MSELoss()
    xt_noise = noise_func(pred_noise, z)  #将预测的x0与真实的x0计算loss
    
    x0_hat = (xt - torch.sqrt(1-Alpha_bar[diffusion_steps]) * pred_noise) / torch.sqrt(Alpha_bar[diffusion_steps])
    x0_hat = x0_hat[:,:,:L-1]  # B, T, F
    x0_loss = noise_func(x0_hat, x[:,:,:L-1])

    # Change for Diff-RNTraj (NYC): the authors' L3 below runs unchanged for spatial_loss='original'
    if spatial_loss == 'original':
        id_sim = torch.einsum('btf,nf->btn',x0_hat,SE)
        id_sim = id_sim.argmax(-1)

        # mask = spatial_A_trans[id_sim[:, :-1], id_sim[:, 1:]] == 1e-10
        # Change for Diff-RNTraj (NYC): spatial_A_trans is a sorted tensor of edge keys, so look up
        # each (road_t, road_t+1) pair in it. mask is True for transitions that are not
        # UTGraph edges, exactly like the dense "== 1e-10" test above.
        pair_keys = id_sim[:, :-1].long() * EDGE_KEY_BASE + id_sim[:, 1:].long()
        mask = ~torch.isin(pair_keys, spatial_A_trans)
        loss = torch.sum(mask).float()
        same = id_sim[:, :-1] == id_sim[:, 1:]
    # Change for Diff-RNTraj (NYC): L3 with a gradient
    else:
        id_sim, idx = candidate_roads(x0_hat, SE, spatial_topk)
        mask, same = transition_stats(id_sim, spatial_A_trans)
        loss = spatial_weight * soft_spatial_loss(x0_hat, SE, spatial_A_trans, idx, spatial_tau)
    stats = {'invalid': mask.float().mean().item(), 'same_road': same.float().mean().item()}

    # return xt_noise, loss, x0_loss
    return xt_noise, loss, x0_loss, stats

def cal_x0_from_noise_ddpm(net, diffusion_hyperparams, batchsize, length,  feature):
    _dh = diffusion_hyperparams
    T, Alpha_bar, Alpha = _dh["T"], _dh["alpha_bar"], _dh["alpha"]
    
    diff_input = std_normal((batchsize, length, feature))
    
    with torch.no_grad():
        for t in range(T-1, -1, -1):
            
            predict_noise = net(diff_input, t)  
            
            coeff1 = 1 / (Alpha[t] ** 0.5)
            coeff2 = (1 - Alpha[t]) / ((1 - Alpha_bar[t]) ** 0.5)
            diff_input = coeff1 * (diff_input - coeff2 * predict_noise)
            
            if t>0:
                noise = std_normal(diff_input.shape)
                sigma = ( (1 - Alpha_bar[t-1]) / (1 - Alpha_bar[t]) * (1 - Alpha[t]) ) ** 0.5
                diff_input += sigma * noise
                
    return diff_input
