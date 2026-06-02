"""Graph ops + multi-scale DGCNN segmentation head (k = 16, 20, 32)."""

import os
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint
import torch.nn as nn
import torch.nn.functional as F

# Chunked knn over batch: each sub-batch still had O(N^2) — use KNN_N_CHUNK below.
KNN_BATCH_CHUNK = max(1, int(os.environ.get("MS_DGCNN_KNN_CHUNK", "1")))
# Query points per matmul: peak dist tensor (bc, m, N) with m<=KNN_N_CHUNK (default 256 ~ 4MB for bc=1,N=4096).
KNN_N_CHUNK = max(64, int(os.environ.get("MS_DGCNN_KNN_N_CHUNK", "256")))
GRAPH_BATCH_CHUNK = max(1, int(os.environ.get("MS_DGCNN_GRAPH_BATCH_CHUNK", "1")))
# Gradient checkpoint each MSG scale during training (saves activation VRAM; ~30% slower).
USE_CHECKPOINT = os.environ.get("MS_DGCNN_CHECKPOINT", "1").lower() not in ("0", "false", "no")


def knn(x, k, batch_chunk=KNN_BATCH_CHUNK, n_chunk=KNN_N_CHUNK):
    """
    kNN indices (B, N, k). Memory-friendly:
    - batch sub-blocks (batch_chunk)
    - query rows in strips of n_chunk so distance never materializes as (bc, N, N).
    """
    b, _, n = x.size()
    device = x.device
    idx_out = torch.empty(b, n, k, dtype=torch.long, device=device)
    bstep = max(1, int(batch_chunk))
    mstep = max(k, int(n_chunk))

    for s in range(0, b, bstep):
        e = min(s + bstep, b)
        xs = x[s:e]
        bc, _, _ = xs.size()
        xx_all = torch.sum(xs ** 2, dim=1, keepdim=True)
        for i0 in range(0, n, mstep):
            i1 = min(i0 + mstep, n)
            xi = xs[:, :, i0:i1]
            # (bc, m, 1) and (bc, 1, n) broadcast with (bc, m, n)
            xx_i = torch.sum(xi ** 2, dim=1, keepdim=False).unsqueeze(-1)
            inner = -2 * torch.bmm(xi.transpose(2, 1), xs)
            pd = -xx_i - inner - xx_all
            idx_out[s:e, i0:i1, :] = pd.topk(k=k, dim=-1)[1]
            del xi, xx_i, inner, pd
        del xs, xx_all
    return idx_out


def get_graph_feature(x, k, idx=None, dim9=False, graph_batch_chunk=GRAPH_BATCH_CHUNK):
    """
    Edge features (B, 2*C, N, k). Chunked over batch: peak memory ~O(chunk*N*k*C), not O(B*N*k*C).
    Uses expand() for center points instead of repeat() to avoid duplicating (B,N,k,C) storage.
    """
    batch_size = x.size(0)
    num_points = x.size(2)
    gchunk = max(1, int(graph_batch_chunk))

    if idx is not None:
        raise ValueError("get_graph_feature: precomputed idx not supported with batch chunking")

    outs = []
    device = x.device
    for s in range(0, batch_size, gchunk):
        e = min(s + gchunk, batch_size)
        xc = x[s:e].contiguous().view(e - s, -1, num_points)
        idx_c = knn(xc[:, 6:], k=k) if dim9 else knn(xc, k=k)
        bc = e - s
        idx_base = torch.arange(0, bc, device=device).view(-1, 1, 1) * num_points
        idx_flat = (idx_c + idx_base).view(-1)
        num_dims = xc.size(1)
        xt = xc.transpose(2, 1).contiguous()
        feat_nn = xt.view(bc * num_points, -1)[idx_flat, :]
        feat_nn = feat_nn.view(bc, num_points, k, num_dims)
        x_center = xt.view(bc, num_points, 1, num_dims).expand(-1, -1, k, -1)
        feat = torch.cat((feat_nn - x_center, x_center), dim=3).permute(0, 3, 1, 2).contiguous()
        outs.append(feat)
        del xc, idx_c, idx_base, idx_flat, xt, feat_nn, x_center

    return torch.cat(outs, dim=0)


class MSGDGCNN_semseg_s3dis(nn.Module):
    """
    S3DIS semantic segmentation with MSG-style multi-scale neighborhoods.

    For each edge-convolution stage, build graphs with K in ``K_LIST``,
    apply shared edge-MLPs, max over neighbors per scale, concat, fuse with Conv1d.
    """

    K_LIST = (16, 20, 32)

    def __init__(self, emb_dims=1024, dropout=0.5):
        super().__init__()
        self.emb_dims = emb_dims
        n_scales = len(self.K_LIST)
        fused_in = 64 * n_scales

        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(64)
        self.bn4 = nn.BatchNorm2d(64)
        self.bn5 = nn.BatchNorm2d(64)
        self.bn6 = nn.BatchNorm1d(emb_dims)
        self.bn7 = nn.BatchNorm1d(512)
        self.bn8 = nn.BatchNorm1d(256)
        self.bn_fuse1 = nn.BatchNorm1d(64)
        self.bn_fuse2 = nn.BatchNorm1d(64)
        self.bn_fuse3 = nn.BatchNorm1d(64)

        self.conv1 = nn.Sequential(
            nn.Conv2d(18, 64, kernel_size=1, bias=False),
            self.bn1,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            self.bn2,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.fuse1 = nn.Sequential(
            nn.Conv1d(fused_in, 64, kernel_size=1, bias=False),
            self.bn_fuse1,
            nn.LeakyReLU(negative_slope=0.2),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
            self.bn3,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            self.bn4,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.fuse2 = nn.Sequential(
            nn.Conv1d(fused_in, 64, kernel_size=1, bias=False),
            self.bn_fuse2,
            nn.LeakyReLU(negative_slope=0.2),
        )

        self.conv5 = nn.Sequential(
            nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
            self.bn5,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.fuse3 = nn.Sequential(
            nn.Conv1d(fused_in, 64, kernel_size=1, bias=False),
            self.bn_fuse3,
            nn.LeakyReLU(negative_slope=0.2),
        )

        self.conv6 = nn.Sequential(
            nn.Conv1d(192, emb_dims, kernel_size=1, bias=False),
            self.bn6,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv7 = nn.Sequential(
            nn.Conv1d(1216, 512, kernel_size=1, bias=False),
            self.bn7,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv8 = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=1, bias=False),
            self.bn8,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.dp1 = nn.Dropout(p=dropout)
        self.conv9 = nn.Conv1d(256, 13, kernel_size=1, bias=False)

    def _forward_scale(self, x, convs, dim9, k):
        feat = get_graph_feature(x, k=k, dim9=dim9)
        if isinstance(convs, (list, tuple)) and len(convs) == 2:
            h = convs[1](convs[0](feat))
        else:
            h = convs(feat)
        return h.max(dim=-1, keepdim=False)[0]

    def _ms_edge_block(self, x, convs, fuse, dim9):
        branches = []
        for k in self.K_LIST:
            if USE_CHECKPOINT and self.training:
                fn = partial(self._forward_scale, convs=convs, dim9=dim9, k=k)
                branches.append(checkpoint(fn, x, use_reentrant=False))
            else:
                branches.append(self._forward_scale(x, convs, dim9, k))
        return fuse(torch.cat(branches, dim=1))

    def forward(self, x):
        num_points = x.size(2)
        x1 = self._ms_edge_block(x, (self.conv1, self.conv2), self.fuse1, dim9=True)
        x2 = self._ms_edge_block(x1, (self.conv3, self.conv4), self.fuse2, dim9=False)
        x3 = self._ms_edge_block(x2, self.conv5, self.fuse3, dim9=False)
        x = torch.cat((x1, x2, x3), dim=1)
        x = self.conv6(x)
        x = x.max(dim=-1, keepdim=True)[0]
        # expand avoids allocating (B,C,N) copy of global vector (repeat would ~double VRAM here)
        x = x.expand(-1, -1, num_points)
        x = torch.cat((x, x1, x2, x3), dim=1)
        x = self.conv7(x)
        x = self.conv8(x)
        x = self.dp1(x)
        return self.conv9(x)
