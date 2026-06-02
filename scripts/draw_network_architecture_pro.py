#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""论文级 MSG-DGCNN 框架图。

推荐（两张清晰分图）:
  python3 scripts/draw_network_architecture_pro.py --save --parts-only

全部输出:
  python3 scripts/draw_network_architecture_pro.py --save
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

plt.rcParams.update(
    {
        "font.sans-serif": [
            "Noto Sans CJK SC",
            "Noto Sans CJK TC",
            "WenQuanYi Zen Hei",
            "SimHei",
            "Microsoft YaHei",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
    }
)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"

C_BG = "#FFFFFF"
C_PANEL_ENC = "#F4F7FB"
C_PANEL_DEC = "#F8F6FA"
C_PANEL_SKIP = "#FFF8F2"
C_PANEL_EDGE = "#C5D0DC"
C_TEXT = "#1F2D3D"
C_TEXT_LIGHT = "#5A6B7D"
C_ARROW = "#4A5F73"
C_ACCENT_INPUT = "#1A7F6E"
C_ACCENT_MS = "#C45A1A"
C_ACCENT_ENC = "#3D5A80"
C_ACCENT_DEC = "#7D4E7A"
C_ACCENT_OUT = "#1A7F6E"
C_SKIP = "#C45A1A"

# 全图（横版/竖版）
FS_PANEL = 12
FS_MAIN = 11.5
FS_SUB = 10
FS_DIM = 9.5
FS_CHIP = 9

# 分图专用（更大字号，便于论文排版）
FS_P_TITLE = 15
FS_P_PANEL = 13
FS_P_MAIN = 13.5
FS_P_SUB = 12
FS_P_DIM = 11.5
FS_P_CHIP = 11
FS_P_NOTE = 10.5


def panel(ax, x, y, w, h, fc, label: str = "", fs=FS_PANEL):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.12",
            facecolor=fc, edgecolor=C_PANEL_EDGE, linewidth=1.0, zorder=0,
        )
    )
    if label:
        ax.text(
            x + 0.2, y + h - 0.28, label, ha="left", va="top",
            fontsize=fs, fontweight="bold", color=C_TEXT_LIGHT, zorder=1,
        )


def module(ax, x, y, w, h, title, subtitle="", dim="", accent=C_ACCENT_ENC, zorder=2,
           fs_main=FS_MAIN, fs_sub=FS_SUB, fs_dim=FS_DIM):
    stripe = 0.08
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.08",
        facecolor="#FFFFFF", edgecolor="#D5DEE8", linewidth=1.0, zorder=zorder))
    ax.add_patch(Rectangle(
        (x + 0.03, y + 0.08), stripe, h - 0.16, facecolor=accent, zorder=zorder + 1))
    cx_t = x + w / 2 + stripe / 2
    cy = y + h / 2
    if subtitle and dim:
        ax.text(cx_t, cy + 0.22, title, ha="center", va="center", fontsize=fs_main,
                fontweight="bold", color=C_TEXT, zorder=zorder + 2)
        ax.text(cx_t, cy - 0.02, subtitle, ha="center", va="center", fontsize=fs_sub,
                color=C_TEXT_LIGHT, zorder=zorder + 2)
        ax.text(cx_t, cy - 0.42, dim, ha="center", va="center", fontsize=fs_dim,
                color=accent, fontweight="bold", fontstyle="italic", zorder=zorder + 2)
    elif subtitle:
        ax.text(cx_t, cy + 0.12, title, ha="center", va="center", fontsize=fs_main,
                fontweight="bold", color=C_TEXT, zorder=zorder + 2)
        ax.text(cx_t, cy - 0.24, subtitle, ha="center", va="center", fontsize=fs_sub,
                color=C_TEXT_LIGHT, zorder=zorder + 2)
    else:
        ax.text(cx_t, cy, title, ha="center", va="center", fontsize=fs_main,
                fontweight="bold", color=C_TEXT, zorder=zorder + 2)
    return x + w


def arrow_h(ax, x0, x1, y, label="", fs=FS_DIM):
    ax.add_patch(FancyArrowPatch(
        (x0, y), (x1, y), arrowstyle="-|>", mutation_scale=13, linewidth=1.2,
        color=C_ARROW, shrinkA=3, shrinkB=3, zorder=3))
    if label:
        ax.text((x0 + x1) / 2, y + 0.28, label, ha="center", va="bottom",
                fontsize=fs, color=C_TEXT_LIGHT, zorder=3)


def arrow_v(ax, x, y0, y1, label="", fs=FS_P_DIM):
    ax.add_patch(FancyArrowPatch(
        (x, y0), (x, y1), arrowstyle="-|>", mutation_scale=14, linewidth=1.2,
        color=C_ARROW, shrinkA=4, shrinkB=4, zorder=3))
    if label:
        ax.text(x + 0.35, (y0 + y1) / 2, label, ha="left", va="center",
                fontsize=fs, color=C_TEXT_LIGHT, zorder=3)


def ms_module(ax, x, y, w, h, index, out_dim, fs_main=FS_MAIN, fs_chip=FS_CHIP, fs_dim=FS_DIM):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.08",
        facecolor="#FFFCF8", edgecolor="#E8C4A8", linewidth=1.0, zorder=2))
    ax.add_patch(Rectangle((x + 0.03, y + 0.1), 0.09, h - 0.2, facecolor=C_ACCENT_MS, zorder=3))
    ax.text(x + w / 2, y + h - 0.28, "多尺度边卷积 %d" % index, ha="center", va="top",
            fontsize=fs_main, fontweight="bold", color=C_TEXT, zorder=4)
    chip_w = (w - 0.5) / 3
    chip_y = y + 0.55
    chip_h = 0.55
    for i, k in enumerate((16, 20, 32)):
        cx = x + 0.25 + i * (chip_w + 0.06)
        ax.add_patch(FancyBboxPatch(
            (cx, chip_y), chip_w, chip_h, boxstyle="round,pad=0.01,rounding_size=0.05",
            facecolor="#FFFFFF", edgecolor="#D5DEE8", linewidth=0.8, zorder=4))
        ax.text(cx + chip_w / 2, chip_y + chip_h / 2, "k = %d" % k, ha="center", va="center",
                fontsize=fs_chip, color=C_TEXT, fontweight="bold", zorder=5)
    ax.text(x + w / 2, y + 0.18, "EdgeConv  →  MaxPool  →  1×1 融合", ha="center", va="bottom",
            fontsize=fs_dim, color=C_TEXT_LIGHT, zorder=4)
    ax.text(x + w + 0.18, y + h / 2, out_dim, ha="left", va="center", fontsize=fs_dim,
            color=C_ACCENT_MS, fontweight="bold", zorder=4)
    return x + w


def ms_module_large(ax, x, y, w, h, index, out_dim):
    return ms_module(ax, x, y, w, h, index, out_dim,
                     fs_main=FS_P_MAIN, fs_chip=FS_P_CHIP, fs_dim=FS_P_DIM)


def draw_horizontal_pro(ax):
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.2)
    cy = 2.55
    mh, mw_ms, mh_s = 1.35, 1.55, 1.05
    panel(ax, 0.25, 0.55, 9.55, 3.65, C_PANEL_ENC, "编码器 Encoder")
    panel(ax, 10.05, 0.55, 5.7, 3.65, C_PANEL_DEC, "解码器 Decoder")
    x = 0.45
    x = module(ax, x, cy - mh_s / 2, 0.95, mh_s, "输入", "XYZ·RGB·归一化", "N×9", C_ACCENT_INPUT)
    arrow_h(ax, x + 0.08, x + 0.42, cy)
    x += 0.42
    for i, out in enumerate(("x₁", "x₂", "x₃"), start=1):
        x = ms_module(ax, x, cy - mh / 2, mw_ms, mh, i, out + "  64×N")
        arrow_h(ax, x + 0.1, x + 0.38, cy, "动态图" if i < 3 else "")
        x += 0.38
    x = module(ax, x, cy - mh_s / 2, 1.05, mh_s, "拼接", "x₁‖x₂‖x₃", "192×N", C_ACCENT_ENC)
    arrow_h(ax, x + 0.08, x + 0.35, cy)
    x += 0.35
    module(ax, x, cy - mh_s / 2, 1.05, mh_s, "嵌入", "1×1 Conv", "1024×N", C_ACCENT_ENC)
    dx = 10.28
    x = module(ax, dx, cy - mh_s / 2, 0.95, mh_s, "块特征 F", "", "1024×N", C_ACCENT_DEC)
    arrow_h(ax, x + 0.08, x + 0.32, cy)
    x += 0.32
    x = module(ax, x, cy - mh_s / 2, 0.88, mh_s, "MaxPool", "全局", "1024", C_ACCENT_DEC)
    arrow_h(ax, x + 0.08, x + 0.32, cy)
    x += 0.32
    x = module(ax, x, cy - mh_s / 2, 0.88, mh_s, "广播", "Expand", "1024×N", C_ACCENT_DEC)
    arrow_h(ax, x + 0.08, x + 0.32, cy)
    x += 0.32
    x = module(ax, x, cy - mh_s / 2, 1.0, mh_s, "融合", "G‖x₁‖x₂‖x₃", "1216×N", C_ACCENT_DEC)
    arrow_h(ax, x + 0.08, x + 0.28, cy)
    x += 0.28
    x = module(ax, x, cy - mh_s / 2, 0.72, mh_s, "MLP", "1×1", "512", C_ACCENT_DEC)
    arrow_h(ax, x + 0.06, x + 0.24, cy)
    x += 0.24
    x = module(ax, x, cy - mh_s / 2, 0.72, mh_s, "", "1×1", "256", C_ACCENT_DEC)
    arrow_h(ax, x + 0.06, x + 0.24, cy, "Drop")
    x += 0.24
    module(ax, x, cy - mh_s / 2, 0.88, mh_s, "输出", "语义 logits", "13×N", C_ACCENT_OUT)
    fuse_x = 13.55
    y1 = 1.75
    for i, sx in enumerate([2.35, 4.55, 6.75]):
        ax.plot([sx, sx, fuse_x], [1.35, y1 - i * 0.08, y1 - i * 0.08],
                color=C_SKIP, lw=1.0, ls="--", zorder=1)
    ax.text(8.2, 1.42, "跳跃连接  Skip: x₁, x₂, x₃", ha="center", fontsize=FS_DIM, color=C_SKIP)
    ax.text(8.0, 0.22,
            r"边特征 $h_{ij}=[f_j-f_i \,\|\, f_i]$     $K\in\{16,20,32\}$     S3DIS 逐点语义分割（13 类）",
            ha="center", va="center", fontsize=FS_DIM, color=C_TEXT_LIGHT)


def draw_vertical_pro(ax):
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 18)
    cx, w, h = 4.0, 5.2, 0.95
    panel(ax, 0.55, 9.35, 6.9, 7.85, C_PANEL_ENC, "编码器")
    panel(ax, 0.55, 0.55, 6.9, 8.55, C_PANEL_DEC, "解码器")
    y = 16.2
    module(ax, cx - w / 2, y - h, w, h, "输入", "N×9", "", C_ACCENT_INPUT)
    y -= h + 0.6
    for i, out in enumerate(("x₁", "x₂", "x₃"), 1):
        ms_module(ax, cx - w / 2, y - 1.35, w, 1.35, i, out + "  64×N")
        y -= 1.65
    module(ax, cx - w / 2, y - h, w, h, "拼接 + 1×1", "192→1024", "", C_ACCENT_ENC)
    y = 7.6
    module(ax, cx - w / 2, y - h, w, h, "MaxPool + 广播", "1024×N", "", C_ACCENT_DEC)
    y -= 1.3
    module(ax, cx - w / 2, y - h, w, h, "融合", "1216×N", "‖ x₁ x₂ x₃", C_ACCENT_DEC)
    y -= 1.3
    module(ax, cx - w / 2, y - h, w * 0.85, h, "分类头", "512→256→13", "Dropout", C_ACCENT_OUT)


def draw_part1_pro(ax):
    """图1：编码器 — 竖向大图，字号加大。"""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14.5)
    panel(ax, 0.35, 0.4, 9.3, 13.5, C_PANEL_ENC, "编码器（多尺度图特征提取）", fs=FS_P_PANEL)
    ax.text(5.0, 13.75, "图 1  编码器结构", ha="center", va="top",
            fontsize=FS_P_TITLE, fontweight="bold", color=C_TEXT)

    cx, bw, mh = 5.0, 6.8, 1.75
    y = 12.5
    h_in = 1.15
    module(ax, cx - bw / 2, y - h_in, bw, h_in, "点云输入",
           "XYZ · RGB · 归一化坐标", "N × 9", C_ACCENT_INPUT,
           fs_main=FS_P_MAIN, fs_sub=FS_P_SUB, fs_dim=FS_P_DIM)
    arrow_v(ax, cx, y - h_in - 0.05, y - h_in - 0.55, "kNN 动态图", FS_P_DIM)
    y -= h_in + 0.65

    for i, out in enumerate(("x₁", "x₂", "x₃"), 1):
        ms_module_large(ax, cx - bw / 2, y - mh, bw, mh, i, "输出  " + out + "   64×N")
        if i < 3:
            arrow_v(ax, cx, y - mh - 0.05, y - mh - 0.55, "更新动态图", FS_P_DIM)
            y -= mh + 0.65
        else:
            y -= mh + 0.35

    h_tail = 1.2
    module(ax, cx - bw / 2, y - h_tail, bw, h_tail, "特征拼接",
           "Concat (x₁, x₂, x₃)", "192 × N", C_ACCENT_ENC,
           fs_main=FS_P_MAIN, fs_sub=FS_P_SUB, fs_dim=FS_P_DIM)
    arrow_v(ax, cx, y - h_tail - 0.05, y - h_tail - 0.5, fs=FS_P_DIM)
    y -= h_tail + 0.55

    module(ax, cx - bw / 2, y - h_tail, bw, h_tail, "通道嵌入",
           "1×1 Conv + BN + LeakyReLU", "1024 × N  →  F", C_ACCENT_ENC,
           fs_main=FS_P_MAIN, fs_sub=FS_P_SUB, fs_dim=FS_P_DIM)

    ax.text(5.0, 0.72,
            r"边特征：$h_{ij} = [f_j - f_i \,\|\, f_i]$    邻域规模：$K \in \{16,\,20,\,32\}$",
            ha="center", va="center", fontsize=FS_P_NOTE, color=C_TEXT_LIGHT)
    ax.text(5.0, 0.35, "输出块特征 F 送入解码器（见图 2）",
            ha="center", va="center", fontsize=FS_P_NOTE, color=C_ACCENT_ENC, fontweight="bold")


def draw_part2_pro(ax):
    """图2：解码器 — 左侧跳跃连接 + 右侧主流程，竖向大图。"""
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 14.5)
    panel(ax, 0.35, 0.4, 11.3, 13.5, C_PANEL_DEC, "解码器（全局—局部融合 · 逐点分类）", fs=FS_P_PANEL)
    ax.text(6.0, 13.75, "图 2  解码器结构", ha="center", va="top",
            fontsize=FS_P_TITLE, fontweight="bold", color=C_TEXT)

    # 左侧：跳跃连接来源
    panel(ax, 0.55, 3.2, 3.35, 8.8, C_PANEL_SKIP, "跳跃连接（来自图 1）", fs=FS_P_SUB)
    skip_cx = 2.22
    skip_ys = [9.8, 7.9, 6.0]
    skip_labels = ("x₁", "x₂", "x₃")
    skip_dims = ("64×N", "64×N", "64×N")
    sw, sh = 2.5, 1.05
    for sy, lab, dim in zip(skip_ys, skip_labels, skip_dims):
        module(ax, skip_cx - sw / 2, sy - sh / 2, sw, sh, lab,
               "多尺度块输出", dim, C_SKIP,
               fs_main=FS_P_MAIN, fs_sub=FS_P_SUB - 1, fs_dim=FS_P_DIM)

    # 右侧：主解码流程
    cx, bw = 7.35, 5.5
    steps = [
        ("块特征 F", "编码器嵌入输出", "1024 × N", C_ACCENT_DEC),
        ("全局 MaxPool", "沿点维取最大值", "1024", C_ACCENT_DEC),
        ("特征广播", "Expand 至 N 个点", "G : 1024 × N", C_ACCENT_DEC),
        ("特征融合", "Concat (G, x₁, x₂, x₃)", "1216 × N", C_ACCENT_DEC),
        ("1×1 卷积", "BN + LeakyReLU", "512 × N", C_ACCENT_DEC),
        ("1×1 卷积", "Dropout (p = 0.5)", "256 × N", C_ACCENT_DEC),
        ("语义输出", "逐点分类 logits", "13 × N", C_ACCENT_OUT),
    ]
    y = 12.4
    h_step = 1.15
    gap = 0.55
    fuse_y = None
    for i, (title, sub, dim, accent) in enumerate(steps):
        module(ax, cx - bw / 2, y - h_step, bw, h_step, title, sub, dim, accent,
               fs_main=FS_P_MAIN, fs_sub=FS_P_SUB, fs_dim=FS_P_DIM)
        if title == "特征融合":
            fuse_y = y - h_step / 2
        if i < len(steps) - 1:
            arrow_v(ax, cx, y - h_step - 0.05, y - h_step - gap + 0.05, fs=FS_P_DIM)
            y -= h_step + gap

    # 跳跃连接虚线 → 融合模块
    fuse_x = cx + bw / 2 + 0.05
    for sy in skip_ys:
        ax.add_patch(FancyArrowPatch(
            (skip_cx + sw / 2 + 0.05, sy), (fuse_x, fuse_y),
            arrowstyle="-|>", mutation_scale=12, linewidth=1.1,
            color=C_SKIP, linestyle="--", shrinkA=4, shrinkB=6, zorder=2,
            connectionstyle="arc3,rad=0.12"))
    ax.text(5.55, fuse_y + 0.55, "Skip 拼接", ha="center", fontsize=FS_P_DIM,
            color=C_SKIP, fontweight="bold")

    ax.text(6.0, 0.72, "S3DIS 室内场景 · 13 类语义标签 · 逐点预测",
            ha="center", va="center", fontsize=FS_P_NOTE, color=C_TEXT_LIGHT)
    ax.text(6.0, 0.35, "输入：块特征 F（图 1）+ 跳跃特征 x₁, x₂, x₃",
            ha="center", va="center", fontsize=FS_P_NOTE, color=C_ACCENT_DEC, fontweight="bold")


def main():
    p = argparse.ArgumentParser(description="生成论文级 MSG-DGCNN 框架图")
    p.add_argument("--save", action="store_true", help="保存到 docs/figures/")
    p.add_argument("--show", action="store_true", help="弹窗预览")
    p.add_argument("--parts-only", action="store_true",
                   help="仅生成两张清晰分图（推荐用于论文）")
    p.add_argument("--dpi", type=int, default=400)
    args = p.parse_args()

    jobs = [
        (draw_part1_pro, "network_architecture_pro_part1.png", (10.0, 14.8)),
        (draw_part2_pro, "network_architecture_pro_part2.png", (12.0, 14.8)),
    ]
    if not args.parts_only:
        jobs = [
            (draw_horizontal_pro, "network_architecture_pro.png", (16.0, 5.4)),
            (draw_vertical_pro, "network_architecture_pro_vertical.png", (8.0, 18.0)),
        ] + jobs

    for draw_fn, name, figsize in jobs:
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        fig.patch.set_facecolor(C_BG)
        draw_fn(ax)
        path = FIG_DIR / name
        if args.save or not args.show:
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.08, facecolor=C_BG)
            plt.close(fig)
            print("已保存:", path.resolve())
        if args.show:
            plt.show()


if __name__ == "__main__":
    main()
