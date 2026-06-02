#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full-room S3DIS semantic segmentation: sliding blocks + vote, export colored PLY/PNG.

Uses the same block preprocessing as ``prepare_data/indoor3d_util.py`` (training HDF5).

Example (conda env pytorch_gpu):
  conda activate pytorch_gpu
  cd /path/to/msdgcnn
  python scripts/export_full_room_semseg.py \\
    --room data/stanford_indoor3d/Area_5_conferenceRoom_1.npy \\
    --checkpoint outputs/ms_dgcnn_a5_s1/models/model_5.t7 \\
    --out-dir docs/figures/full_room
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PREP = os.path.join(ROOT, "prepare_data")
if PREP not in sys.path:
    sys.path.insert(0, PREP)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import indoor3d_util  # noqa: E402
from ms_dgcnn_s3dis.visualization import (  # noqa: E402
    S3DIS_PALETTE,
    labels_to_colors,
    write_ascii_ply_xyz_rgb,
)


def collect_block_grid(data_xyz: np.ndarray, block_size: float, stride: float):
    """Corner positions (xbeg, ybeg) covering the room XY extent."""
    limit = np.amax(data_xyz, axis=0)
    num_block_x = int(np.ceil((limit[0] - block_size) / stride)) + 1
    num_block_y = int(np.ceil((limit[1] - block_size) / stride)) + 1
    corners = []
    for i in range(num_block_x):
        for j in range(num_block_y):
            corners.append((i * stride, j * stride))
    return corners


def block_to_model_input(
    block_xyzrgb: np.ndarray,
    max_room_xyz: np.ndarray,
    block_size: float,
) -> np.ndarray:
    """
    (N, 6) XYZRGB [rgb 0-1] -> (num_point, 9) with centering + normalized xyz channels.
    """
    pts = block_xyzrgb.astype(np.float64).copy()
    minx = float(np.min(pts[:, 0]))
    miny = float(np.min(pts[:, 1]))
    norm = np.zeros((pts.shape[0], 9), dtype=np.float32)
    norm[:, 0:3] = pts[:, 0:3]
    norm[:, 3:6] = pts[:, 3:6]
    norm[:, 6] = pts[:, 0] / max_room_xyz[0]
    norm[:, 7] = pts[:, 1] / max_room_xyz[1]
    norm[:, 8] = pts[:, 2] / max_room_xyz[2]
    norm[:, 0] -= minx + block_size / 2.0
    norm[:, 1] -= miny + block_size / 2.0
    return norm


def iter_block_chunks(n_in_block: int, num_point: int):
    """
  Yield (model_local_idx, n_vote) for each forward pass.
  model_local_idx has length num_point (pad if needed); only first n_vote preds are used.
    """
    if n_in_block <= 0:
        return
    if n_in_block <= num_point:
        yield np.arange(n_in_block), n_in_block
        return
    for start in range(0, n_in_block, num_point):
        end = min(start + num_point, n_in_block)
        real = np.arange(start, end)
        n_vote = real.size
        if n_vote < num_point:
            pad = np.random.choice(n_in_block, num_point - n_vote, replace=True)
            model_idx = np.concatenate([real, pad])
        else:
            model_idx = real
        yield model_idx, n_vote


def semantic_vote_predict_room(
    room_npy: str,
    model,
    device,
    num_point: int = 4096,
    block_size: float = 1.0,
    stride: float = 0.5,
    batch_blocks: int = 8,
    seed: int = 42,
):
    """
    Returns room xyz (N,3), gt labels (N,), pred labels (N,) in original room coordinates.
    """
    import torch

    data_label = np.load(room_npy)
    data = data_label[:, 0:6].astype(np.float64).copy()
    data[:, 3:6] /= 255.0
    label = data_label[:, -1].astype(np.uint8)
    n = data.shape[0]
    max_room = np.amax(data[:, 0:3], axis=0)
    max_room = np.maximum(max_room, 1e-6)

    vote_logits = np.zeros((n, 13), dtype=np.float64)
    vote_count = np.zeros(n, dtype=np.float64)

    corners = collect_block_grid(data[:, 0:3], block_size, stride)
    np.random.seed(seed)
    model.eval()

    block_tensors = []
    block_point_ids = []
    n_chunks = 0

    def flush_batch():
        if not block_tensors:
            return
        batch = np.stack(block_tensors, axis=0).astype(np.float32)
        t = torch.from_numpy(batch).to(device).permute(0, 2, 1)
        with torch.no_grad():
            out = model(t)
        out = out.permute(0, 2, 1).cpu().numpy()
        for bi, orig_ids in enumerate(block_point_ids):
            for pi, oid in enumerate(orig_ids):
                vote_logits[oid] += out[bi, pi]
                vote_count[oid] += 1.0
        block_tensors.clear()
        block_point_ids.clear()

    for bi, (xbeg, ybeg) in enumerate(corners):
        xcond = (data[:, 0] <= xbeg + block_size) & (data[:, 0] >= xbeg)
        ycond = (data[:, 1] <= ybeg + block_size) & (data[:, 1] >= ybeg)
        cond = xcond & ycond
        idx = np.where(cond)[0]
        if idx.size < 100:
            continue
        block = data[idx]
        for model_idx, n_vote in iter_block_chunks(idx.size, num_point):
            n_chunks += 1
            global_ids = idx[model_idx[:n_vote]]
            feat = block_to_model_input(block[model_idx], max_room, block_size)
            block_tensors.append(feat)
            block_point_ids.append(global_ids.tolist())
            if len(block_tensors) >= batch_blocks:
                flush_batch()
    flush_batch()
    print("Processed %d block chunks over %d grid cells." % (n_chunks, len(corners)))

    unseen = vote_count < 1e-6
    if np.any(unseen):
        print("Warning: %d / %d points never voted; assign label 0." % (unseen.sum(), n))
        vote_count[unseen] = 1.0

    pred = np.argmax(vote_logits / vote_count[:, None], axis=1).astype(np.uint8)
    return data[:, 0:3], label, pred


def subsample_for_vis(xyz, labels, max_points: int, seed: int = 0):
    n = xyz.shape[0]
    if n <= max_points:
        return xyz, labels
    rng = np.random.RandomState(seed)
    idx = rng.choice(n, max_points, replace=False)
    return xyz[idx], labels[idx]


def _setup_cjk_font():
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    for name in ("Noto Sans CJK SC", "Noto Sans CJK TC", "WenQuanYi Zen Hei", "SimHei"):
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return


def _vis_cap(xyz, labels, vis_max_points: int, seed: int):
    if vis_max_points <= 0 or xyz.shape[0] <= vis_max_points:
        return xyz, labels
    return subsample_for_vis(xyz, labels, vis_max_points, seed)


def render_room_png(
    xyz,
    labels,
    out_path: str,
    title: str,
    vis_max_points: int = 0,
    elev: float = 25,
    azim: float = -60,
    dpi: int = 250,
    point_size: float = 0.8,
):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    xyz_p, lab_p = _vis_cap(xyz, labels, vis_max_points, 1)
    rgb_f = labels_to_colors(lab_p).astype(np.float64) / 255.0

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        xyz_p[:, 0],
        xyz_p[:, 1],
        xyz_p[:, 2],
        c=rgb_f,
        s=point_size,
        linewidths=0,
        alpha=0.95,
        rasterized=True,
    )
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title, fontsize=11)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  matplotlib 3d:", out_path, "(%d pts)" % xyz_p.shape[0])


def render_bev_png(
    xyz,
    labels,
    out_path: str,
    title: str,
    vis_max_points: int = 0,
    dpi: int = 300,
    point_size: float = 1.2,
):
    import matplotlib.pyplot as plt

    xyz_p, lab_p = _vis_cap(xyz, labels, vis_max_points, 2)
    rgb_f = labels_to_colors(lab_p).astype(np.float64) / 255.0
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.scatter(
        xyz_p[:, 0],
        xyz_p[:, 1],
        c=rgb_f,
        s=point_size,
        linewidths=0,
        alpha=0.98,
        rasterized=True,
    )
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title)
    ax.grid(True, alpha=0.15)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  matplotlib bev:", out_path, "(%d pts)" % xyz_p.shape[0])


def _room_center(xyz: np.ndarray) -> np.ndarray:
    return (xyz.min(axis=0) + xyz.max(axis=0)) * 0.5


def _view_rotation_matrix(elev_deg: float, azim_deg: float) -> np.ndarray:
    """Same convention as matplotlib ``view_init(elev, azim)`` (approx.)."""
    elev = np.deg2rad(elev_deg)
    azim = np.deg2rad(azim_deg)
    cz, sz = np.cos(azim), np.sin(azim)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    ce, se = np.cos(elev), np.sin(elev)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]])
    return Rx @ Rz


def _project_view(
    xyz: np.ndarray,
    elev_deg: float,
    azim_deg: float,
    center: np.ndarray | None = None,
):
    """
    Map 3D points to 2D screen (u, v) and depth for painter ordering.
    Screen axes: u = rotated X, v = rotated Z, depth = rotated Y.
    """
    if center is None:
        center = _room_center(xyz)
    rel = xyz - center
    rot = rel @ _view_rotation_matrix(elev_deg, azim_deg).T
    return rot[:, 0], rot[:, 2], rot[:, 1]


def render_view_raster(
    xyz: np.ndarray,
    labels: np.ndarray,
    out_path: str,
    elev_deg: float,
    azim_deg: float,
    res: int = 3600,
    dpi: int = 300,
    title: str = "",
    xlabel: str = "screen u",
    ylabel: str = "screen v",
    margin: float = 0.04,
    depth_painter: bool = True,
):
    """Oblique / side perspective: all points, z-ordered painting for 3D occlusion."""
    import matplotlib.pyplot as plt

    u, v, depth = _project_view(xyz, elev_deg, azim_deg)
    xmin, xmax = float(u.min()), float(u.max())
    vmin, vmax = float(v.min()), float(v.max())
    dx = (xmax - xmin) * margin + 1e-9
    dy = (vmax - vmin) * margin + 1e-9
    xmin -= dx
    xmax += dx
    vmin -= dy
    vmax += dy

    ix = np.clip(((u - xmin) / (xmax - xmin) * (res - 1)).astype(np.int32), 0, res - 1)
    iy = np.clip(((v - vmin) / (vmax - vmin) * (res - 1)).astype(np.int32), 0, res - 1)

    colors = labels_to_colors(labels).astype(np.float64) / 255.0
    img = np.ones((res, res, 3), dtype=np.float64)

    if depth_painter:
        order = np.lexsort((depth, iy, ix))
        img[iy[order], ix[order]] = colors[order]
        filled = int(np.sum(np.any(img < 0.999, axis=2)))
    else:
        cnt = np.zeros((res, res), dtype=np.float64)
        np.add.at(img[:, :, 0], (iy, ix), colors[:, 0])
        np.add.at(img[:, :, 1], (iy, ix), colors[:, 1])
        np.add.at(img[:, :, 2], (iy, ix), colors[:, 2])
        np.add.at(cnt, (iy, ix), 1.0)
        mask = cnt > 0
        img[mask] /= cnt[mask, None]
        img[~mask] = 1.0
        filled = int(mask.sum())

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(
        img,
        origin="lower",
        extent=[xmin, xmax, vmin, vmax],
        aspect="equal",
        interpolation="nearest",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(
        "  raster view (elev=%.0f azim=%.0f):" % (elev_deg, azim_deg),
        out_path,
        "(%d pts, %d px)" % (xyz.shape[0], filled),
    )


def render_multiview_panel(
    xyz: np.ndarray,
    labels: np.ndarray,
    out_path: str,
    room_title: str,
    res: int = 2800,
    dpi: int = 280,
):
    """2×2: 鸟瞰 / 室内斜视角 / 侧视(X–Z) / 侧视(Y–Z)."""
    import matplotlib.pyplot as plt

    views = [
        ("鸟瞰 (XY)", 90, -90, "X (m)", "Y (m)"),
        ("室内斜视角", 24, -52, "", ""),
        ("侧视 (X–Z)", 0, 0, "X (m)", "Z (m)"),
        ("侧视 (Y–Z)", 0, 90, "Y (m)", "Z (m)"),
    ]

    def _paint(elev, azim):
        if elev == 90 and azim == -90:
            u, v, depth = xyz[:, 0], xyz[:, 1], -xyz[:, 2]
        elif elev == 0 and azim == 0:
            u, v, depth = xyz[:, 0], xyz[:, 2], xyz[:, 1]
        elif elev == 0 and azim == 90:
            u, v, depth = xyz[:, 1], xyz[:, 2], xyz[:, 0]
        else:
            u, v, depth = _project_view(xyz, elev, azim)
        xmin, xmax = float(u.min()), float(u.max())
        vmin, vmax = float(v.min()), float(v.max())
        m = 0.04
        dx = (xmax - xmin) * m + 1e-9
        dy = (vmax - vmin) * m + 1e-9
        xmin -= dx
        xmax += dx
        vmin -= dy
        vmax += dy
        ix = np.clip(((u - xmin) / (xmax - xmin) * (res - 1)).astype(np.int32), 0, res - 1)
        iy = np.clip(((v - vmin) / (vmax - vmin) * (res - 1)).astype(np.int32), 0, res - 1)
        colors = labels_to_colors(labels).astype(np.float64) / 255.0
        img = np.ones((res, res, 3), dtype=np.float64)
        order = np.lexsort((depth, iy, ix))
        img[iy[order], ix[order]] = colors[order]
        return img, (xmin, xmax, vmin, vmax)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(room_title + " · 多视角语义着色（全点）", fontsize=13, y=0.98)
    for ax, (name, elev, azim, xl, yl) in zip(axes.flat, views):
        im, ext = _paint(elev, azim)
        ax.imshow(
            im,
            origin="lower",
            extent=[ext[0], ext[1], ext[2], ext[3]],
            aspect="equal",
            interpolation="nearest",
        )
        ax.set_title(name, fontsize=11)
        if xl:
            ax.set_xlabel(xl, fontsize=9)
        if yl:
            ax.set_ylabel(yl, fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  multiview panel:", out_path)


def render_bev_raster(
    xyz: np.ndarray,
    labels: np.ndarray,
    out_path: str,
    res: int = 3200,
    dpi: int = 300,
    title: str = "",
    margin: float = 0.02,
):
    """
    Project ALL points to a high-res grid (color average per pixel).
    Produces a dense, room-shaped figure without sparse scatter gaps.
    """
    import matplotlib.pyplot as plt

    x, y = xyz[:, 0], xyz[:, 1]
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    dx = (xmax - xmin) * margin + 1e-9
    dy = (ymax - ymin) * margin + 1e-9
    xmin -= dx
    xmax += dx
    ymin -= dy
    ymax += dy

    ix = np.clip(((x - xmin) / (xmax - xmin) * (res - 1)).astype(np.int32), 0, res - 1)
    iy = np.clip(((y - ymin) / (ymax - ymin) * (res - 1)).astype(np.int32), 0, res - 1)

    colors = labels_to_colors(labels).astype(np.float64)
    img = np.zeros((res, res, 3), dtype=np.float64)
    cnt = np.zeros((res, res), dtype=np.float64)
    np.add.at(img[:, :, 0], (iy, ix), colors[:, 0] / 255.0)
    np.add.at(img[:, :, 1], (iy, ix), colors[:, 1] / 255.0)
    np.add.at(img[:, :, 2], (iy, ix), colors[:, 2] / 255.0)
    np.add.at(cnt, (iy, ix), 1.0)
    mask = cnt > 0
    img[mask] /= cnt[mask, None]
    img[~mask] = 1.0

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(
        img,
        origin="lower",
        extent=[xmin, xmax, ymin, ymax],
        aspect="equal",
        interpolation="nearest",
    )
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    if title:
        ax.set_title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    covered = int(mask.sum())
    print(
        "  raster bev:",
        out_path,
        "(%d pts -> %d px filled, res=%d)" % (xyz.shape[0], covered, res),
    )


def render_bev_raster_side_by_side(
    xyz: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    out_path: str,
    res: int = 3200,
    dpi: int = 300,
):
    """GT | Pred dense BEV in one figure."""
    import matplotlib.pyplot as plt

    def _accumulate(lab):
        x, y = xyz[:, 0], xyz[:, 1]
        xmin, xmax = float(x.min()), float(x.max())
        ymin, ymax = float(y.min()), float(y.max())
        m = 0.02
        dx = (xmax - xmin) * m + 1e-9
        dy = (ymax - ymin) * m + 1e-9
        xmin -= dx
        xmax += dx
        ymin -= dy
        ymax += dy
        ix = np.clip(((x - xmin) / (xmax - xmin) * (res - 1)).astype(np.int32), 0, res - 1)
        iy = np.clip(((y - ymin) / (ymax - ymin) * (res - 1)).astype(np.int32), 0, res - 1)
        colors = labels_to_colors(lab).astype(np.float64)
        img = np.zeros((res, res, 3), dtype=np.float64)
        cnt = np.zeros((res, res), dtype=np.float64)
        np.add.at(img[:, :, 0], (iy, ix), colors[:, 0] / 255.0)
        np.add.at(img[:, :, 1], (iy, ix), colors[:, 1] / 255.0)
        np.add.at(img[:, :, 2], (iy, ix), colors[:, 2] / 255.0)
        np.add.at(cnt, (iy, ix), 1.0)
        mask = cnt > 0
        img[mask] /= cnt[mask, None]
        img[~mask] = 1.0
        return img, (xmin, xmax, ymin, ymax)

    img_gt, ext = _accumulate(gt)
    img_pr, _ = _accumulate(pred)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, im, t in zip(axes, (img_gt, img_pr), ("(a) 真值", "(b) 预测")):
        ax.imshow(im, origin="lower", extent=[ext[0], ext[1], ext[2], ext[3]], aspect="equal", interpolation="nearest")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title(t)
    fig.suptitle("S3DIS 整房间语义分割鸟瞰（全点投影）", fontsize=12, y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  raster compare:", out_path)


def save_room_cache(npz_path: str, xyz, gt, pred):
    np.savez_compressed(npz_path, xyz=xyz.astype(np.float32), gt=gt, pred=pred)
    print("Cache:", npz_path)


def load_room_cache(npz_path: str):
    d = np.load(npz_path)
    return d["xyz"].astype(np.float64), d["gt"].astype(np.uint8), d["pred"].astype(np.uint8)


def export_all_figures(
    xyz,
    gt,
    pred,
    room_name: str,
    out_dir: str,
    ply_subsample: int,
    vis_max_points: int,
    split_tag: str = "",
    multiview_only: bool = False,
):
    tag = (" · " + split_tag) if split_tag else ""
    title_base = "%s · MS-DGCNN%s" % (room_name.replace("_", " "), tag)

    if multiview_only:
        render_multiview_panel(
            xyz,
            pred,
            os.path.join(out_dir, "%s_pred_multiview_dense.png" % room_name),
            room_title=title_base + " · 预测",
        )
        render_multiview_panel(
            xyz,
            gt,
            os.path.join(out_dir, "%s_gt_multiview_dense.png" % room_name),
            room_title=title_base + " · 真值",
        )
        print("Multiview-only done:", out_dir)
        return

    if ply_subsample and xyz.shape[0] > ply_subsample:
        rng = np.random.RandomState(10)
        idx = rng.choice(xyz.shape[0], ply_subsample, replace=False)
        xyz_w, gt_w, pred_w = xyz[idx], gt[idx], pred[idx]
    else:
        xyz_w, gt_w, pred_w = xyz, gt, pred

    ply_gt = os.path.join(out_dir, "%s_gt.ply" % room_name)
    ply_pred = os.path.join(out_dir, "%s_pred.ply" % room_name)
    write_ascii_ply_xyz_rgb(ply_gt, xyz_w, labels_to_colors(gt_w))
    write_ascii_ply_xyz_rgb(ply_pred, xyz_w, labels_to_colors(pred_w))
    print("PLY (%d pts):" % xyz_w.shape[0], ply_pred)

    # Dense BEV: rasterize all room points (best for thesis still images)
    render_bev_raster(
        xyz,
        pred,
        os.path.join(out_dir, "%s_pred_bev_dense.png" % room_name),
        res=3600,
        title=title_base + " · 预测（全点密集）",
    )
    render_bev_raster(
        xyz,
        gt,
        os.path.join(out_dir, "%s_gt_bev_dense.png" % room_name),
        res=3600,
        title=title_base + " · 真值（全点密集）",
    )
    render_bev_raster_side_by_side(
        xyz,
        gt,
        pred,
        os.path.join(out_dir, "%s_gt_pred_bev_dense.png" % room_name),
        res=3600,
    )

    # Oblique / side views (easier to recognize walls, table, chairs)
    render_view_raster(
        xyz,
        pred,
        os.path.join(out_dir, "%s_pred_view_corner_dense.png" % room_name),
        elev_deg=24,
        azim_deg=-52,
        title=title_base + " · 室内斜视角（预测）",
        xlabel="",
        ylabel="",
    )
    render_view_raster(
        xyz,
        gt,
        os.path.join(out_dir, "%s_gt_view_corner_dense.png" % room_name),
        elev_deg=24,
        azim_deg=-52,
        title=title_base + " · 室内斜视角（真值）",
    )
    render_view_raster(
        xyz,
        pred,
        os.path.join(out_dir, "%s_pred_view_side_xz_dense.png" % room_name),
        elev_deg=0,
        azim_deg=0,
        title=title_base + " · 侧视 X–Z（预测）",
        xlabel="X (m)",
        ylabel="Z (m)",
    )
    render_multiview_panel(
        xyz,
        pred,
        os.path.join(out_dir, "%s_pred_multiview_dense.png" % room_name),
        room_title=title_base,
    )
    render_multiview_panel(
        xyz,
        gt,
        os.path.join(out_dir, "%s_gt_multiview_dense.png" % room_name),
        room_title=title_base + " · 真值",
    )

    # 3D scatter with as many points as matplotlib can handle
    mpl_cap = vis_max_points if vis_max_points > 0 else xyz.shape[0]
    render_room_png(
        xyz,
        pred,
        os.path.join(out_dir, "%s_pred_3d_dense.png" % room_name),
        title_base + " · 预测三维",
        vis_max_points=mpl_cap,
        point_size=0.35,
        dpi=250,
    )

    # Matplotlib scatter BEV (optional, fewer gaps than before)
    render_bev_png(
        xyz,
        pred,
        os.path.join(out_dir, "%s_pred_bev.png" % room_name),
        title_base + " · 预测鸟瞰",
        vis_max_points=mpl_cap,
        point_size=1.5,
    )
    render_bev_png(
        xyz,
        gt,
        os.path.join(out_dir, "%s_gt_bev.png" % room_name),
        title_base + " · 真值鸟瞰",
        vis_max_points=mpl_cap,
        point_size=1.5,
    )


def main():
    parser = argparse.ArgumentParser(description="Full-room semantic seg export (S3DIS).")
    parser.add_argument(
        "--room",
        default=os.path.join(ROOT, "data/stanford_indoor3d/Area_5_conferenceRoom_1.npy"),
    )
    parser.add_argument(
        "--checkpoint",
        default=os.path.join(ROOT, "outputs/ms_dgcnn_a5_s1/models/model_5.t7"),
    )
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "docs/figures/full_room"))
    parser.add_argument("--num-points", type=int, default=4096)
    parser.add_argument("--block-size", type=float, default=1.0)
    parser.add_argument("--stride", type=float, default=0.5)
    parser.add_argument("--batch-blocks", type=int, default=16)
    parser.add_argument(
        "--ply-subsample",
        type=int,
        default=0,
        help="Max points in PLY (0 = save all room points)",
    )
    parser.add_argument(
        "--vis-max-points",
        type=int,
        default=0,
        help="Matplotlib max points (0 = all, capped at 800k internally)",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Skip inference; load <room_name>_cache.npz from out-dir",
    )
    parser.add_argument(
        "--multiview-only",
        action="store_true",
        help="Only export 4-panel multiview PNG (still runs inference unless --render-only)",
    )
    parser.add_argument(
        "--split-tag",
        type=str,
        default="",
        help="Extra tag in figure title, e.g. 训练集",
    )
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    _setup_cjk_font()
    room_name = os.path.splitext(os.path.basename(args.room))[0]
    os.makedirs(args.out_dir, exist_ok=True)
    cache_npz = os.path.join(args.out_dir, "%s_cache.npz" % room_name)

    if args.render_only:
        if not os.path.isfile(cache_npz):
            raise SystemExit("Missing cache: %s (run without --render-only first)" % cache_npz)
        xyz, gt, pred = load_room_cache(cache_npz)
        print("Loaded cache:", cache_npz, "points:", xyz.shape[0])
    else:
        import torch

        from ms_dgcnn_s3dis.model import MSGDGCNN_semseg_s3dis

        device = torch.device(
            "cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu"
        )
        model = MSGDGCNN_semseg_s3dis().to(device)
        sd = torch.load(args.checkpoint, map_location=device)
        if next(iter(sd.keys())).startswith("module."):
            sd = {k[7:]: v for k, v in sd.items()}
        model.load_state_dict(sd)

        print("Room:", args.room)
        print("Device:", device)
        xyz, gt, pred = semantic_vote_predict_room(
            args.room,
            model,
            device,
            num_point=args.num_points,
            block_size=args.block_size,
            stride=args.stride,
            batch_blocks=args.batch_blocks,
        )
        acc = float((gt == pred).mean())
        print("Room point accuracy: %.4f (%.2f%%)" % (acc, acc * 100))
        print("Points:", xyz.shape[0])
        save_room_cache(cache_npz, xyz, gt, pred)

    export_all_figures(
        xyz,
        gt,
        pred,
        room_name,
        args.out_dir,
        ply_subsample=args.ply_subsample,
        vis_max_points=args.vis_max_points,
        split_tag=args.split_tag,
        multiview_only=args.multiview_only,
    )
    print("Done. Thesis: *_pred_multiview_dense.png or *_pred_view_corner_dense.png")
    print("Directory:", args.out_dir)


if __name__ == "__main__":
    main()
