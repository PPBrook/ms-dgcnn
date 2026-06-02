#!/usr/bin/env python3
"""
MSG-DGCNN 结构框图（论文推荐版）
- 完整图：network_architecture.png（--save）
- 拆分图：part1 特征提取、part2 解码（--split）
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "WenQuanYi Zen Hei",
    "WenQuanYi Micro Hei",
    "SimHei",
    "Microsoft YaHei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
OUT_FULL = FIG_DIR / "network_architecture.png"
OUT_PART1 = FIG_DIR / "network_architecture_part1.png"
OUT_PART2 = FIG_DIR / "network_architecture_part2.png"

FS_TITLE = 14
FS_BOX = 12
FS_BLOCK = 12.5
FS_BRANCH = 10.5
FS_CAPTION = 10.5
FS_LEGEND = 11

CX = 5.0
BW = 6.8
BX = CX - BW / 2

PAD_BOX_ARROW = 0.08
ARROW_LEN = 0.38
CAPTION_LEN = 0.34
GAP_AFTER_STAGE = 0.10

MS_H = 2.28
IN_H = 0.88
STAGE_H = 0.68
STAGE_H_DET = 0.78  # part2 解码段：略高以容纳两行说明


class Layout:
    def __init__(self, ax, y_start=16.0):
        self.ax = ax
        self.y = y_start

    def _box(self, h, text, fc, ec, fs=FS_BOX):
        self.y -= h
        self.ax.add_patch(
            FancyBboxPatch(
                (BX, self.y),
                BW,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.07",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.25,
            )
        )
        self.ax.text(
            BX + BW / 2,
            self.y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
        )
        return self.y

    def arrow_down(self):
        y0 = self.y - PAD_BOX_ARROW
        y1 = y0 - ARROW_LEN
        self.ax.add_patch(
            FancyArrowPatch(
                (CX, y0),
                (CX, y1),
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.15,
                color="#444",
                shrinkA=0,
                shrinkB=0,
            )
        )
        self.y = y1 - PAD_BOX_ARROW

    def caption(self, text):
        self.y -= CAPTION_LEN
        cy = self.y + CAPTION_LEN / 2
        self.ax.text(CX, cy, text, ha="center", va="center", fontsize=FS_CAPTION, color="#666")
        self.y -= GAP_AFTER_STAGE

    def ms_block(self, title, in_ch, out_name):
        h = MS_H
        fc, ec = "#FFF4E6", "#C45C26"
        self.y -= h
        y = self.y
        self.ax.add_patch(
            FancyBboxPatch(
                (BX, y),
                BW,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.07",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.25,
            )
        )
        self.ax.text(
            BX + BW / 2,
            y + h - 0.22,
            title,
            ha="center",
            va="top",
            fontsize=FS_BLOCK,
            fontweight="bold",
            color=ec,
        )
        pad_x, pad_top = 0.24, 0.78
        inner_w = BW - 2 * pad_x
        bw = (inner_w - 0.18) / 3
        by, bh = y + 0.56, h - pad_top - 0.58
        for i, k in enumerate((16, 20, 32)):
            self._box_at(
                BX + pad_x + i * (bw + 0.09),
                by,
                bw,
                bh,
                "k=%d\n边卷积\n最大池化" % k,
                "#FFFFFF",
                "#AAAAAA",
                FS_BRANCH,
            )
        self._box_at(
            BX + pad_x,
            y + 0.15,
            inner_w,
            0.38,
            "拼接 → 1×1 融合（192→64）",
            "#FFE8CC",
            ec,
            FS_BRANCH,
        )
        self.ax.text(BX - 0.28, y + h / 2, in_ch, ha="right", va="center", fontsize=FS_BRANCH, color="#444")
        self.ax.text(BX + BW + 0.28, y + h / 2, out_name, ha="left", va="center", fontsize=FS_BRANCH, color=ec)
        self.y -= GAP_AFTER_STAGE
        return self.y

    def _box_at(self, x, y, w, h, text, fc, ec, fs):
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.015,rounding_size=0.05",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.0,
            )
        )
        self.ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def _title(ax, line1, line2=None, y_top=17.78):
    text = line1 if not line2 else line1 + "\n" + line2
    ax.text(CX, y_top, text, ha="center", va="top", fontsize=FS_TITLE, fontweight="bold", linespacing=1.15)


def _draw_encoder_body(L):
    L._box(IN_H, "输入：N 点 × 9 维\n（坐标 · RGB · 归一化坐标）", "#E8F8E8", "#3D7A3D")
    L.arrow_down()
    L.caption("动态 k 近邻图（基于 XYZ）")
    L.ms_block("多尺度边卷积块 1", "9×N", "→ x1")
    L.arrow_down()
    L.caption("动态 k 近邻图（基于 64 维特征）")
    L.ms_block("多尺度边卷积块 2", "64×N", "→ x2")
    L.arrow_down()
    L.caption("动态 k 近邻图（基于 64 维特征）")
    L.ms_block("多尺度边卷积块 3", "64×N", "→ x3")
    L.arrow_down()
    L._box(STAGE_H, "拼接 x1 ‖ x2 ‖ x3 → 192 通道", "#F0E8FF", "#6B4C9A")
    L.arrow_down()
    L._box(STAGE_H, "1×1 卷积：192 → 1024（BN + LeakyReLU）", "#F0E8FF", "#6B4C9A")


def _draw_decoder_body(L, leading_arrow=True, detailed=False):
    h = STAGE_H_DET if detailed else STAGE_H
    if leading_arrow:
        L.arrow_down()
    if not detailed:
        L._box(h, "全局最大池化 → 广播至各点", "#FFF0F5", "#9A4C6B")
        L.arrow_down()
        L._box(h, "拼接 [全局 ‖ x1 ‖ x2 ‖ x3] → 512 → 256", "#FFF0F5", "#9A4C6B")
        L.arrow_down()
        L._box(h, "Dropout(0.5) → 1×1 卷积 → 13 类 / 点", "#E8F8E8", "#3D7A3D")
        return

    L._box(
        h,
        "逐点块特征 F（来自上图）\nshape：1024 × N",
        "#F0E8FF",
        "#6B4C9A",
    )
    L.arrow_down()
    L._box(
        h,
        "全局 MaxPool（沿点数维 N）\n→ 块级向量 G（1024 维）",
        "#FFF0F5",
        "#9A4C6B",
    )
    L.arrow_down()
    L._box(
        h,
        "Expand 广播至各点\nG → G_bcast（1024 × N，每点相同）",
        "#FFF0F5",
        "#9A4C6B",
    )
    L.arrow_down()
    L._box(
        h + 0.08,
        "通道维拼接（跳跃连接）\n[G_bcast ‖ x1 ‖ x2 ‖ x3] → 1216 × N",
        "#FFF0F5",
        "#9A4C6B",
    )
    L.arrow_down()
    L._box(h, "1×1 卷积：1216 → 512\n（BN + LeakyReLU）", "#FFF0F5", "#9A4C6B")
    L.arrow_down()
    L._box(h, "1×1 卷积：512 → 256\n（BN + LeakyReLU）", "#FFF0F5", "#9A4C6B")
    L.arrow_down()
    L._box(h * 0.85, "Dropout（p = 0.5）", "#F5F5F5", "#888888", fs=FS_CAPTION)
    L.arrow_down()
    L._box(h, "1×1 卷积：256 → 13\n逐点语义 logits（13 × N）", "#E8F8E8", "#3D7A3D")


def _draw_skip_inputs(ax, y_row_center):
    """part2 顶部：来自 part1 的 x1/x2/x3 跳跃特征示意。"""
    labels = [("x1", "64×N"), ("x2", "64×N"), ("x3", "64×N")]
    sw = 1.55
    total_w = 3 * sw + 2 * 0.12
    x0 = CX - total_w / 2
    y = y_row_center - 0.35
    sh = 0.7
    for i, (name, dim) in enumerate(labels):
        x = x0 + i * (sw + 0.12)
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                sw,
                sh,
                boxstyle="round,pad=0.02,rounding_size=0.05",
                facecolor="#FFF4E6",
                edgecolor="#C45C26",
                linewidth=1.1,
            )
        )
        ax.text(
            x + sw / 2,
            y + sh / 2,
            "%s\n%s" % (name, dim),
            ha="center",
            va="center",
            fontsize=FS_BRANCH,
            color="#C45C26",
        )
    ax.text(
        CX,
        y + sh + 0.18,
        "← 来自上图的多尺度局部特征（跳跃连接）",
        ha="center",
        va="bottom",
        fontsize=FS_CAPTION,
        color="#C45C26",
    )
    # 虚线汇入下方拼接层
    y_target = y - 0.55
    for i in range(3):
        x = x0 + i * (sw + 0.12) + sw / 2
        ax.add_patch(
            FancyArrowPatch(
                (x, y),
                (CX + (i - 1) * 0.35, y_target),
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=1.0,
                color="#C45C26",
                linestyle="dashed",
                shrinkA=2,
                shrinkB=2,
            )
        )


def draw_full(ax):
    _title(ax, "多尺度动态图神经网络")
    L = Layout(ax, y_start=17.48)
    _draw_encoder_body(L)
    _draw_decoder_body(L)
    ax.text(
        BX,
        max(0.25, L.y - 0.15),
        r"边特征 $h_{ij}=[f_j-f_i \,\|\, f_i]$　·　$K\in\{16,20,32\}$　·　嵌入维 1024",
        fontsize=FS_LEGEND,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.4", fc="#F7F7F7", ec="#CCC"),
    )


def draw_part1(ax):
    L = Layout(ax, y_start=17.48)
    _draw_encoder_body(L)
    leg_y = L.y - 0.55
    ax.text(
        BX,
        leg_y,
        r"边特征 $h_{ij}=[f_j-f_i \,\|\, f_i]$　·　$K\in\{16,20,32\}$",
        fontsize=FS_LEGEND,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F7F7F7", ec="#CCC"),
    )
    ax.set_ylim(leg_y - 0.25, 17.55)


def draw_part2(ax):
    y_top = 12.85
    _draw_skip_inputs(ax, y_top)
    L = Layout(ax, y_start=y_top - 1.15)
    _draw_decoder_body(L, leading_arrow=False, detailed=True)
    ax.set_ylim(L.y - 0.35, y_top + 0.55)


def _render(draw_fn, figsize, ylim=(0, 17.85)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 10)
    ax.set_ylim(ylim[0], ylim[1])
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.01)
    draw_fn(ax)
    return fig


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")


def parse_args():
    p = argparse.ArgumentParser(description="绘制 MSG-DGCNN 结构框图")
    p.add_argument("--show", action="store_true", default=True)
    p.add_argument("--no-show", dest="show", action="store_false")
    p.add_argument("--save", action="store_true", help="保存完整图 network_architecture.png")
    p.add_argument(
        "--split",
        action="store_true",
        help="保存拆分图 part1、part2",
    )
    p.add_argument("-o", "--output", type=Path, default=OUT_FULL)
    return p.parse_args()


def main():
    args = parse_args()
    jobs = []

    if args.split:
        jobs.append((_render(draw_part1, (8, 12.5)), OUT_PART1))
        jobs.append((_render(draw_part2, (8, 10.5)), OUT_PART2))

    if args.save:
        jobs.append((_render(draw_full, (8, 16.2), ylim=(0, 17.85)), args.output))

    if not jobs:
        jobs.append((_render(draw_full, (8, 16.2)), None))

    for fig, path in jobs:
        if path is not None:
            _save(fig, path)
            print("已保存:", path.resolve())
        if not args.show:
            plt.close(fig)

    if args.show:
        print("关闭所有预览窗口即结束。")
        plt.show()


if __name__ == "__main__":
    main()
