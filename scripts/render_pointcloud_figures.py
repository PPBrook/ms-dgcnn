#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Render publication-style semantic point cloud figures from training PLY exports.

Example:
  python3 scripts/render_pointcloud_figures.py \\
    --ply-dir outputs/ms_dgcnn_a5_s1/vis/pointclouds \\
    --epoch 75 --split test --sample 0 \\
    --out-dir docs/figures
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _setup_cjk_font():
    """Prefer a CJK font so Chinese titles/legend render in thesis figures."""
    from matplotlib import font_manager

    candidates = (
        "Noto Sans CJK SC",
        "Noto Sans CJK TC",
        "WenQuanYi Zen Hei",
        "SimHei",
        "Microsoft YaHei",
    )
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None

S3DIS_CLASS_NAMES = (
    "ceiling",
    "floor",
    "wall",
    "beam",
    "column",
    "window",
    "door",
    "table",
    "chair",
    "sofa",
    "bookcase",
    "board",
    "clutter",
)

S3DIS_PALETTE = np.array(
    [
        [233, 229, 107],
        [95, 156, 176],
        [179, 116, 81],
        [81, 163, 148],
        [171, 186, 127],
        [139, 57, 167],
        [31, 119, 180],
        [255, 127, 14],
        [214, 39, 40],
        [148, 103, 189],
        [140, 86, 75],
        [227, 119, 194],
        [127, 127, 127],
    ],
    dtype=np.uint8,
)

# Chinese labels for thesis figures (order matches S3DIS_CLASS_NAMES)
S3DIS_CLASS_NAMES_ZH = (
    "天花板",
    "地面",
    "墙面",
    "梁",
    "柱",
    "窗",
    "门",
    "桌子",
    "椅子",
    "沙发",
    "书柜",
    "板",
    "杂物",
)


def read_ply_xyz_rgb(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read minimal ASCII PLY with xyz + uchar rgb."""
    with open(path) as f:
        if f.readline().strip() != "ply":
            raise ValueError("Not a PLY file: %s" % path)
        n_verts = None
        while True:
            line = f.readline().strip()
            if line.startswith("element vertex"):
                n_verts = int(line.split()[-1])
            if line == "end_header":
                break
        if n_verts is None:
            raise ValueError("No vertex count in %s" % path)
        data = np.loadtxt(f, max_rows=n_verts)
    xyz = data[:, :3].astype(np.float64)
    rgb = np.clip(data[:, 3:6], 0, 255).astype(np.uint8)
    return xyz, rgb


def _set_axes_equal_3d(ax, xyz):
    """Equal scale on 3D axes so walls/floor do not look sheared."""
    centers = (xyz.max(axis=0) + xyz.min(axis=0)) * 0.5
    spans = xyz.max(axis=0) - xyz.min(axis=0)
    radius = float(np.max(spans)) * 0.55
    for i, c in enumerate(centers):
        ax.set_xlim(centers[0] - radius, centers[0] + radius) if i == 0 else None
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def _scatter_3d(ax, xyz, rgb, title, elev=22, azim=-58, point_size=6.0):
    rgb_f = rgb.astype(np.float64) / 255.0
    ax.scatter(
        xyz[:, 0],
        xyz[:, 1],
        xyz[:, 2],
        c=rgb_f,
        s=point_size,
        depthshade=True,
        linewidths=0,
        alpha=0.92,
        rasterized=True,
    )
    _set_axes_equal_3d(ax, xyz)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title, fontsize=11, pad=8)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, alpha=0.2)


def _scatter_semantic(ax, xyz, rgb, title, point_size=3.5, elev=None, azim=None):
    rgb_f = rgb.astype(np.float64) / 255.0
    if elev is None:
        ax.scatter(
            xyz[:, 0],
            xyz[:, 1],
            c=rgb_f,
            s=point_size,
            linewidths=0,
            alpha=0.95,
            rasterized=True,
        )
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
    else:
        ax.scatter(
            xyz[:, 0],
            xyz[:, 2],
            c=rgb_f,
            s=point_size,
            linewidths=0,
            alpha=0.95,
            rasterized=True,
        )
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.25, linewidth=0.5)


def render_triptych(
    gt_path: str,
    pred_path: str,
    err_path: str,
    out_path: str,
    subtitle: str,
    dpi: int = 300,
):
    """BEV: GT | Pred | error mask (red = wrong)."""
    xyz_gt, rgb_gt = read_ply_xyz_rgb(gt_path)
    xyz_pr, rgb_pr = read_ply_xyz_rgb(pred_path)
    xyz_er, rgb_er = read_ply_xyz_rgb(err_path)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    fig.suptitle(subtitle, fontsize=12, y=1.02)
    _scatter_semantic(axes[0], xyz_gt, rgb_gt, "(a) 真值（GT）")
    _scatter_semantic(axes[1], xyz_pr, rgb_pr, "(b) 预测（Pred）")
    _scatter_semantic(axes[2], xyz_er, rgb_er, "(c) 错分（红）")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_gt_pred_pair(
    gt_path: str,
    pred_path: str,
    out_path: str,
    subtitle: str,
    dpi: int = 300,
):
    """Two-panel BEV + XZ side view inset style — single row GT|Pred with XZ below optional."""
    xyz_gt, rgb_gt = read_ply_xyz_rgb(gt_path)
    xyz_pr, rgb_pr = read_ply_xyz_rgb(pred_path)

    fig = plt.figure(figsize=(12.0, 5.2))
    fig.suptitle(subtitle, fontsize=12, y=0.98)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.28, wspace=0.12)

    ax00 = fig.add_subplot(gs[0, 0])
    ax01 = fig.add_subplot(gs[0, 1])
    ax10 = fig.add_subplot(gs[1, 0])
    ax11 = fig.add_subplot(gs[1, 1])

    _scatter_semantic(ax00, xyz_gt, rgb_gt, "鸟瞰 · 真值（GT）")
    _scatter_semantic(ax01, xyz_pr, rgb_pr, "鸟瞰 · 预测（Pred）")
    _scatter_semantic(ax10, xyz_gt, rgb_gt, "侧视 X–Z · 真值", elev=1)
    _scatter_semantic(ax11, xyz_pr, rgb_pr, "侧视 X–Z · 预测", elev=1)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_legend(out_path: str, use_zh: bool = True, dpi: int = 200):
    names = S3DIS_CLASS_NAMES_ZH if use_zh else S3DIS_CLASS_NAMES
    palette = S3DIS_PALETTE.astype(np.float64) / 255.0
    fig, ax = plt.subplots(figsize=(3.2, 5.0))
    handles = [
        Patch(facecolor=palette[i], edgecolor="0.3", label=names[i])
        for i in range(len(names))
    ]
    ax.legend(handles=handles, loc="center", frameon=False, fontsize=9)
    ax.axis("off")
    ax.set_title("S3DIS 语义类别", fontsize=10)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_3d_gt_pred(
    gt_path: str,
    pred_path: str,
    out_path: str,
    subtitle: str,
    scene_note: str,
    dpi: int = 300,
    elev: float = 22,
    azim: float = -58,
):
    """3D perspective GT vs Pred — easier to recognize walls/floor/furniture than BEV alone."""
    xyz_gt, rgb_gt = read_ply_xyz_rgb(gt_path)
    xyz_pr, rgb_pr = read_ply_xyz_rgb(pred_path)

    fig = plt.figure(figsize=(13.5, 5.8))
    fig.suptitle(subtitle, fontsize=12, y=0.98)
    fig.text(0.5, 0.93, scene_note, ha="center", fontsize=9.5, color="#444")

    ax0 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1 = fig.add_subplot(1, 2, 2, projection="3d")
    _scatter_3d(ax0, xyz_gt, rgb_gt, "(a) 真值语义着色", elev=elev, azim=azim, point_size=7)
    _scatter_3d(ax1, xyz_pr, rgb_pr, "(b) 预测语义着色", elev=elev, azim=azim, point_size=7)

    plt.subplots_adjust(top=0.86, wspace=0.05)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_3d_with_legend(
    gt_path: str,
    pred_path: str,
    out_path: str,
    subtitle: str,
    scene_note: str,
    dpi: int = 300,
    elev: float = 22,
    azim: float = -58,
):
    """3D GT | Pred + compact legend (recommended for thesis)."""
    xyz_gt, rgb_gt = read_ply_xyz_rgb(gt_path)
    xyz_pr, rgb_pr = read_ply_xyz_rgb(pred_path)

    fig = plt.figure(figsize=(15.5, 6.2))
    fig.suptitle(subtitle, fontsize=12, y=0.98)
    fig.text(0.43, 0.91, scene_note, ha="center", fontsize=9.5, color="#444")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.38], wspace=0.06)

    ax0 = fig.add_subplot(gs[0, 0], projection="3d")
    ax1 = fig.add_subplot(gs[0, 1], projection="3d")
    _scatter_3d(ax0, xyz_gt, rgb_gt, "(a) 真值", elev=elev, azim=azim, point_size=7)
    _scatter_3d(ax1, xyz_pr, rgb_pr, "(b) 预测", elev=elev, azim=azim, point_size=7)

    ax_leg = fig.add_subplot(gs[0, 2])
    palette = S3DIS_PALETTE.astype(np.float64) / 255.0
    handles = [
        Patch(facecolor=palette[i], edgecolor="0.35", label=S3DIS_CLASS_NAMES_ZH[i])
        for i in range(len(S3DIS_CLASS_NAMES_ZH))
    ]
    ax_leg.legend(handles=handles, loc="center left", frameon=False, fontsize=8)
    ax_leg.axis("off")

    plt.subplots_adjust(top=0.84)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rgb_to_label(rgb: np.ndarray) -> np.ndarray:
    diff = rgb[:, None, :].astype(np.int16) - S3DIS_PALETTE[None, :, :].astype(np.int16)
    return np.argmin(np.abs(diff).sum(axis=2), axis=1)


def scene_note_from_labels(rgb: np.ndarray) -> str:
    """Short Chinese description of dominant classes in the block."""
    lab = rgb_to_label(rgb)
    names = S3DIS_CLASS_NAMES_ZH
    order = np.bincount(lab, minlength=len(names))
    top = np.argsort(-order)[:4]
    parts = [names[i] for i in top if order[i] > 60]
    return "本块主要类别：" + "、".join(parts) + "（S3DIS 室内点云块，约 4096 点）"


def pick_recommended_presets(ply_dir: str, epoch: int) -> list[dict]:
    """Curated blocks that look like indoor structure in 3D (not flat ceiling/floor strips)."""
    presets = [
        {
            "name": "room_corner",
            "split": "train",
            "sample": 0,
            "elev": 20,
            "azim": -52,
            "desc": "墙+地面+天花+门，呈房间角落",
        },
        {
            "name": "furniture",
            "split": "test",
            "sample": 1,
            "elev": 24,
            "azim": -135,
            "desc": "桌子+书柜+地面+天花",
        },
    ]
    out = []
    for p in presets:
        paths = ply_paths(ply_dir, epoch, p["split"], p["sample"])
        if os.path.isfile(paths["gt"]):
            out.append({**p, "paths": paths})
    return out


def render_composite_with_legend(
    gt_path: str,
    pred_path: str,
    err_path: str,
    out_path: str,
    subtitle: str,
    dpi: int = 300,
):
    """GT | Pred | errors + color legend (thesis-ready)."""
    xyz_gt, rgb_gt = read_ply_xyz_rgb(gt_path)
    xyz_pr, rgb_pr = read_ply_xyz_rgb(pred_path)
    xyz_er, rgb_er = read_ply_xyz_rgb(err_path)

    fig = plt.figure(figsize=(16.0, 4.6))
    fig.suptitle(subtitle, fontsize=12, y=1.02)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.42], wspace=0.08)

    for i, (xyz, rgb, title) in enumerate(
        [
            (xyz_gt, rgb_gt, "(a) 真值"),
            (xyz_pr, rgb_pr, "(b) 预测"),
            (xyz_er, rgb_er, "(c) 错分"),
        ]
    ):
        ax = fig.add_subplot(gs[0, i])
        _scatter_semantic(ax, xyz, rgb, title)

    ax_leg = fig.add_subplot(gs[0, 3])
    palette = S3DIS_PALETTE.astype(np.float64) / 255.0
    handles = [
        Patch(facecolor=palette[i], edgecolor="0.35", label=S3DIS_CLASS_NAMES_ZH[i])
        for i in range(len(S3DIS_CLASS_NAMES_ZH))
    ]
    ax_leg.legend(handles=handles, loc="center left", frameon=False, fontsize=8)
    ax_leg.axis("off")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def ply_paths(ply_dir: str, epoch: int, split: str, sample: int) -> dict[str, str]:
    base = os.path.join(
        ply_dir, "epoch_%04d_%s_sample%d" % (epoch, split, sample)
    )
    return {
        "gt": base + "_gt.ply",
        "pred": base + "_pred.ply",
        "errors": base + "_errors.ply",
    }


def main():
    _setup_cjk_font()
    parser = argparse.ArgumentParser(description="Render thesis point cloud color figures from PLY.")
    parser.add_argument(
        "--ply-dir",
        default=os.path.join(ROOT, "outputs/ms_dgcnn_a5_s1/vis/pointclouds"),
    )
    parser.add_argument("--epoch", type=int, default=75)
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument(
        "--out-dir",
        default=os.path.join(ROOT, "docs/figures"),
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--mode",
        default="recommended",
        choices=("recommended", "3d", "bev", "all"),
        help="recommended: 3D room+furniture presets; bev: flat bird's-eye only",
    )
    args = parser.parse_args()

    if args.mode == "recommended":
        presets = pick_recommended_presets(args.ply_dir, args.epoch)
        if not presets:
            raise SystemExit("No PLY files for epoch %d" % args.epoch)
        render_legend(
            os.path.join(args.out_dir, "s3dis_semantic_legend_zh.png"),
            use_zh=True,
            dpi=args.dpi,
        )
        for p in presets:
            paths = p["paths"]
            xyz, rgb = read_ply_xyz_rgb(paths["gt"])
            note = scene_note_from_labels(rgb) + "；" + p["desc"]
            subtitle = (
                "S3DIS 室内点云语义分割（epoch %d，MS-DGCNN，Area 5 实验）"
                % args.epoch
            )
            tag = "ep%03d_%s_%s" % (args.epoch, p["split"], p["name"])
            render_3d_with_legend(
                paths["gt"],
                paths["pred"],
                os.path.join(args.out_dir, "pointcloud_3d_%s.png" % tag),
                subtitle,
                note,
                dpi=args.dpi,
                elev=p["elev"],
                azim=p["azim"],
            )
            print("Wrote pointcloud_3d_%s.png" % tag)
        print("Recommended thesis figure: pointcloud_3d_ep075_train_room_corner.png")
        return

    paths = ply_paths(args.ply_dir, args.epoch, args.split, args.sample)
    for k, p in paths.items():
        if not os.path.isfile(p):
            raise SystemExit("Missing %s file: %s" % (k, p))

    tag = "ep%03d_%s_sample%d" % (args.epoch, args.split, args.sample)
    subtitle = (
        "S3DIS Area 5 测试块语义着色（epoch %d，mIoU 最优附近）· MS-DGCNN"
        % args.epoch
    )

    xyz_gt, rgb_gt = read_ply_xyz_rgb(paths["gt"])
    scene_note = scene_note_from_labels(rgb_gt)

    if args.mode in ("3d", "all"):
        render_3d_with_legend(
            paths["gt"],
            paths["pred"],
            os.path.join(args.out_dir, "pointcloud_3d_%s.png" % tag),
            subtitle,
            scene_note,
            dpi=args.dpi,
        )
        render_3d_gt_pred(
            paths["gt"],
            paths["pred"],
            os.path.join(args.out_dir, "pointcloud_3d_%s_pair.png" % tag),
            subtitle,
            scene_note,
            dpi=args.dpi,
        )

    if args.mode in ("bev", "all"):
        render_composite_with_legend(
            paths["gt"],
            paths["pred"],
            paths["errors"],
            os.path.join(args.out_dir, "pointcloud_semseg_%s_composite.png" % tag),
            subtitle,
            dpi=args.dpi,
        )
        render_triptych(
            paths["gt"],
            paths["pred"],
            paths["errors"],
            os.path.join(args.out_dir, "pointcloud_semseg_%s_bev_triptych.png" % tag),
            subtitle,
            dpi=args.dpi,
        )
        render_gt_pred_pair(
            paths["gt"],
            paths["pred"],
            os.path.join(args.out_dir, "pointcloud_semseg_%s_gt_pred_views.png" % tag),
            subtitle,
            dpi=args.dpi,
        )

    render_legend(
        os.path.join(args.out_dir, "s3dis_semantic_legend_zh.png"),
        use_zh=True,
        dpi=args.dpi,
    )

    # Copy best-epoch BEV from training vis if present
    fig_src = os.path.join(
        os.path.dirname(args.ply_dir),
        "figures",
        "bev_test_gt_epoch%04d.png" % args.epoch,
    )
    fig_pr = os.path.join(
        os.path.dirname(args.ply_dir),
        "figures",
        "bev_test_pred_epoch%04d.png" % args.epoch,
    )
    if os.path.isfile(fig_src) and os.path.isfile(fig_pr):
        import shutil

        for src, name in (
            (fig_src, "bev_test_gt_epoch%04d.png" % args.epoch),
            (fig_pr, "bev_test_pred_epoch%04d.png" % args.epoch),
        ):
            shutil.copy2(src, os.path.join(args.out_dir, name))
        print("Copied training BEV PNGs to", args.out_dir)

    print("Wrote figures to", args.out_dir)
    for name in sorted(os.listdir(args.out_dir)):
        if name.startswith("pointcloud_") or name.startswith("s3dis_") or name.startswith("bev_test"):
            print(" ", name)


if __name__ == "__main__":
    main()
