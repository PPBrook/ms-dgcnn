#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2×2 indoor oblique (corner) view: train vs test, GT vs Pred.

Uses caches from export_full_room_semseg.py:
  docs/figures/full_room_train/Area_1_conferenceRoom_1_cache.npz
  docs/figures/full_room/Area_5_conferenceRoom_1_cache.npz

Example:
  conda activate pytorch_gpu
  python scripts/render_train_test_corner_compare.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from scripts.export_full_room_semseg import (  # noqa: E402
    _project_view,
    _setup_cjk_font,
    labels_to_colors,
    load_room_cache,
)

# Match export_full_room_semseg corner view
ELEV = 24
AZIM = -52
RES = 3600


def paint_corner(xyz, labels, res=RES, elev=ELEV, azim=AZIM):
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


def main():
    import matplotlib.pyplot as plt

    _setup_cjk_font()

    train_npz = os.path.join(
        ROOT, "docs/figures/full_room_train/Area_1_conferenceRoom_1_cache.npz"
    )
    test_npz = os.path.join(
        ROOT, "docs/figures/full_room/Area_5_conferenceRoom_1_cache.npz"
    )
    out_path = os.path.join(
        ROOT, "docs/figures/train_test_corner_compare_dense.png"
    )

    for p in (train_npz, test_npz):
        if not os.path.isfile(p):
            raise SystemExit("Missing cache (run export_full_room_semseg first): %s" % p)

    xyz_tr, gt_tr, pred_tr = load_room_cache(train_npz)
    xyz_te, gt_te, pred_te = load_room_cache(test_npz)

    panels = [
        ("(a) 训练集 · 真值\nArea 1 conferenceRoom 1", xyz_tr, gt_tr),
        ("(b) 训练集 · 预测", xyz_tr, pred_tr),
        ("(c) 测试集 · 真值\nArea 5 conferenceRoom 1", xyz_te, gt_te),
        ("(d) 测试集 · 预测", xyz_te, pred_te),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(
        "S3DIS 室内斜视角语义分割对比（MS-DGCNN，epoch 75 权重）",
        fontsize=13,
        y=0.98,
    )

    for ax, (title, xyz, lab) in zip(axes.flat, panels):
        im, ext = paint_corner(xyz, lab)
        ax.imshow(
            im,
            origin="lower",
            extent=[ext[0], ext[1], ext[2], ext[3]],
            aspect="equal",
            interpolation="nearest",
        )
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote:", out_path)

    # Pred-only 1×2 (train | test) for compact thesis figure
    out_pred = os.path.join(ROOT, "docs/figures/train_test_corner_pred_compare_dense.png")
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))
    fig2.suptitle("室内斜视角预测对比：训练集 vs 测试集（Area 5 留出）", fontsize=12, y=1.02)
    for ax, title, xyz, lab in zip(
        axes2,
        ["训练集预测（Area 1）", "测试集预测（Area 5）"],
        [xyz_tr, xyz_te],
        [pred_tr, pred_te],
    ):
        im, ext = paint_corner(xyz, lab)
        ax.imshow(
            im,
            origin="lower",
            extent=[ext[0], ext[1], ext[2], ext[3]],
            aspect="equal",
            interpolation="nearest",
        )
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    fig2.savefig(out_pred, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print("Wrote:", out_pred)


if __name__ == "__main__":
    main()
