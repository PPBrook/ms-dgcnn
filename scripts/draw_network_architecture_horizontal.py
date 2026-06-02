#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
横版 MSG-DGCNN 数据流框图（答辩 PPT / 宽屏插图）。

输出：
  docs/figures/network_architecture_horizontal.png      — 全流程（推荐 PPT）
  docs/figures/network_architecture_horizontal_enc.png — 仅编码器
  docs/figures/network_architecture_horizontal_dec.png — 仅解码器

用法：
  python3 scripts/draw_network_architecture_horizontal.py --save --no-show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Noto Sans CJK TC",
    "WenQuanYi Zen Hei",
    "SimHei",
    "Microsoft YaHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"

FS_TITLE = 16  # unused when show_title=False
FS_BOX = 14
FS_SMALL = 12
FS_DIM = 12
FS_LEGEND = 12

# canvas (inches): 16:9 for PPT（无顶栏标题，字号加大）
FIG_W, FIG_H = 16.0, 4.6
Y_MAIN = 2.35
BOX_H = 1.65
BOX_H_TALL = 2.15
GAP_X = 0.42
ARROW_W = 0.55


class HLayout:
    def __init__(self, ax, x0: float = 0.35, y: float = Y_MAIN):
        self.ax = ax
        self.x = x0
        self.y = y

    def box(
        self,
        w: float,
        text: str,
        fc: str,
        ec: str,
        h: float | None = None,
        fs: int = FS_BOX,
        bold: bool = False,
    ) -> float:
        h = h or BOX_H
        self.ax.add_patch(
            FancyBboxPatch(
                (self.x, self.y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.35,
            )
        )
        self.ax.text(
            self.x + w / 2,
            self.y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold" if bold else "normal",
            linespacing=1.12,
        )
        x_left = self.x
        self.x += w
        return x_left

    def arrow(self, label: str = ""):
        x0 = self.x + 0.06
        x1 = self.x + ARROW_W
        yc = self.y + BOX_H / 2
        self.ax.add_patch(
            FancyArrowPatch(
                (x0, yc),
                (x1, yc),
                arrowstyle="-|>",
                mutation_scale=14,
                linewidth=1.2,
                color="#444",
            )
        )
        if label:
            self.ax.text(
                (x0 + x1) / 2,
                yc + 0.38,
                label,
                ha="center",
                va="bottom",
                fontsize=FS_DIM,
                color="#555",
            )
        self.x = x1 + GAP_X

    def ms_block(self, title: str, out_name: str, w: float = 1.75) -> None:
        h = BOX_H_TALL
        fc, ec = "#FFF4E6", "#C45C26"
        x0 = self.x
        self.ax.add_patch(
            FancyBboxPatch(
                (x0, self.y - (h - BOX_H) / 2),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.35,
            )
        )
        yc = self.y + BOX_H / 2
        self.ax.text(
            x0 + w / 2,
            yc + 0.42,
            title,
            ha="center",
            va="center",
            fontsize=FS_BOX,
            fontweight="bold",
            color=ec,
        )
        self.ax.text(
            x0 + w / 2,
            yc - 0.05,
            "k=16 | 20 | 32\n边卷积·池化·1×1融合",
            ha="center",
            va="center",
            fontsize=FS_SMALL,
        )
        self.ax.text(
            x0 + w / 2,
            yc - 0.62,
            out_name,
            ha="center",
            va="center",
            fontsize=FS_DIM,
            color=ec,
        )
        self.x = x0 + w


def _title(ax, text: str, y: float = 4.55):
    ax.text(8.0, y, text, ha="center", va="center", fontsize=FS_TITLE, fontweight="bold")


def draw_encoder_horizontal(ax):
    L = HLayout(ax, x0=0.4, y=2.5)
    L.box(1.15, "输入\nN×9", "#E8F8E8", "#3D7A3D")
    L.arrow("XYZ\n建图")
    L.ms_block("块 1", "→ x₁  64×N")
    L.arrow("动态图")
    L.ms_block("块 2", "→ x₂  64×N")
    L.arrow("动态图")
    L.ms_block("块 3", "→ x₃  64×N")
    L.arrow("")
    L.box(1.35, "拼接\nx₁‖x₂‖x₃\n192×N", "#F0E8FF", "#6B4C9A", h=BOX_H_TALL)
    L.arrow("")
    L.box(1.25, "1×1 卷积\n192→1024", "#F0E8FF", "#6B4C9A", h=BOX_H_TALL)
    ax.text(
        L.x + 0.15,
        0.55,
        r"边特征 $h_{ij}=[f_j-f_i \,\|\, f_i]$　$K\in\{16,20,32\}$",
        fontsize=FS_LEGEND,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F7F7F7", ec="#CCC"),
    )


def draw_decoder_horizontal(ax):
    L = HLayout(ax, x0=0.35, y=2.5)
    L.box(1.2, "块特征 F\n1024×N", "#F0E8FF", "#6B4C9A", h=BOX_H_TALL)
    L.arrow("")
    L.box(1.15, "全局\nMaxPool", "#FFF0F5", "#9A4C6B")
    L.arrow("")
    L.box(1.2, "广播\n1024×N", "#FFF0F5", "#9A4C6B")
    L.arrow("‖ x₁ x₂ x₃")
    L.box(1.45, "拼接\n1216×N", "#FFF0F5", "#9A4C6B", h=BOX_H_TALL)
    L.arrow("")
    L.box(1.05, "1×1\n512×N", "#FFF0F5", "#9A4C6B")
    L.arrow("")
    L.box(1.05, "1×1\n256×N", "#FFF0F5", "#9A4C6B")
    L.arrow("Dropout")
    L.box(1.15, "输出\n13×N", "#E8F8E8", "#3D7A3D", h=BOX_H_TALL, bold=True)


def draw_full_horizontal(ax):
    L = HLayout(ax, x0=0.25, y=2.45)
    h = 1.45

    L.box(1.05, "输入\nN×9", "#E8F8E8", "#3D7A3D", h=h)
    L.arrow()
    L.ms_block("块1", "x₁", w=1.58)
    L.arrow("")
    L.ms_block("块2", "x₂", w=1.58)
    L.arrow("")
    L.ms_block("块3", "x₃", w=1.58)
    L.arrow("")
    L.box(1.12, "拼接\n→1024", "#F0E8FF", "#6B4C9A", h=h)
    L.arrow("")
    L.box(1.02, "MaxPool\n+广播", "#FFF0F5", "#9A4C6B", h=h)
    L.arrow("‖skip")
    L.box(1.12, "融合\n1216", "#FFF0F5", "#9A4C6B", h=h)
    L.arrow("")
    L.box(0.92, "512", "#FFF0F5", "#9A4C6B", h=h)
    L.arrow("")
    L.box(0.92, "256", "#FFF0F5", "#9A4C6B", h=h)
    L.arrow("")
    L.box(1.05, "13类\nlogits", "#E8F8E8", "#3D7A3D", h=h, bold=True)

    y_skip = 1.05
    for x_off in (2.05, 4.25, 6.45):
        ax.add_patch(
            FancyArrowPatch(
                (x_off, y_skip + 0.95),
                (11.35, y_skip + 0.12),
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.1,
                color="#C45C26",
                linestyle="dashed",
                connectionstyle="arc3,rad=0.15",
            )
        )
    ax.text(7.2, y_skip - 0.12, "跳跃连接 x₁, x₂, x₃", ha="center", fontsize=FS_SMALL, color="#C45C26")

    ax.text(
        8.0,
        0.28,
        r"$h_{ij}=[f_j-f_i \,\|\, f_i]$　·　逐点 1×1 卷积　·　S3DIS 13 类",
        ha="center",
        fontsize=FS_LEGEND,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F7F7F7", ec="#CCC"),
    )


def _render(draw_fn, figsize=(FIG_W, FIG_H), xlim=(0, 16.2)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(xlim[0], xlim[1])
    ax.set_ylim(0, 4.35)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    draw_fn(ax)
    return fig


def main():
    p = argparse.ArgumentParser(description="横版 MSG-DGCNN 数据流框图（PPT）")
    p.add_argument("--save", action="store_true")
    p.add_argument("--show", action="store_true", default=False)
    p.add_argument("--no-show", dest="show", action="store_false")
    args = p.parse_args()

    jobs = [
        (draw_full_horizontal, FIG_DIR / "network_architecture_horizontal.png", (16.0, 4.6), (0, 16.2)),
        (draw_encoder_horizontal, FIG_DIR / "network_architecture_horizontal_enc.png", (14.5, 4.6), (0, 11.5)),
        (draw_decoder_horizontal, FIG_DIR / "network_architecture_horizontal_dec.png", (12.5, 4.6), (0, 10.2)),
    ]

    for draw_fn, path, figsize, xlim in jobs:
        fig = _render(draw_fn, figsize=figsize, xlim=xlim)
        if args.save:
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
            print("已保存:", path.resolve())
        if not args.show:
            plt.close(fig)

    if args.show:
        plt.show()
    elif not args.save:
        # default: save all
        for draw_fn, path, figsize, xlim in jobs:
            fig = _render(draw_fn, figsize=figsize, xlim=xlim)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
            print("已保存:", path.resolve())
            plt.close(fig)


if __name__ == "__main__":
    main()
