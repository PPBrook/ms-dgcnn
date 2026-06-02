# -*- coding: utf-8 -*-
"""
Training / evaluation visualization: TensorBoard, Matplotlib figures, PLY point clouds,
confusion matrices, class distributions, optional Weights & Biases.
"""

from __future__ import print_function

import json
import os
import warnings
from collections import defaultdict

import numpy as np
import torch

# Headless-safe backend
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover
    SummaryWriter = None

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

# Distinct RGB palette for semantic classes (0–255)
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


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def write_ascii_ply_xyz_rgb(path, xyz, rgb_uint8):
    """Write minimal ASCII PLY with xyz + uchar rgb."""
    n = xyz.shape[0]
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write("element vertex %d\n" % n)
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(n):
            f.write(
                "%.6f %.6f %.6f %d %d %d\n"
                % (
                    xyz[i, 0],
                    xyz[i, 1],
                    xyz[i, 2],
                    int(rgb_uint8[i, 0]),
                    int(rgb_uint8[i, 1]),
                    int(rgb_uint8[i, 2]),
                )
            )


def labels_to_colors(labels_np, palette=S3DIS_PALETTE):
    labels_np = np.clip(labels_np.astype(np.int64), 0, len(palette) - 1)
    return palette[labels_np]


class ExperimentVisualizer(object):
    """
    Aggregates many visualization sinks under ``vis_root``:

    - ``tensorboard/`` — scalars, histograms, PR-style curves from probs
    - ``figures/`` — PNG curves, confusion matrices, IoU bars, distributions
    - ``pointclouds/`` — colored PLY (pred / gt / error mask)
    - ``metrics_history.json`` — numeric log for external plotting
    - ``index.html`` — simple gallery of latest figures
    """

    def __init__(
        self,
        vis_root,
        num_classes=13,
        enable_tensorboard=True,
        enable_matplotlib=True,
        enable_pointclouds=True,
        wandb_run=None,
        confusion_max_points=400000,
        pointcloud_subsample=8192,
    ):
        self.vis_root = vis_root
        self.num_classes = num_classes
        self.enable_tb = bool(enable_tensorboard and SummaryWriter is not None)
        self.enable_mpl = enable_matplotlib
        self.enable_pc = enable_pointclouds
        self.wandb_run = wandb_run
        self.confusion_max_points = int(confusion_max_points)
        self.pointcloud_subsample = int(pointcloud_subsample)

        _ensure_dir(vis_root)
        self.tb_dir = os.path.join(vis_root, "tensorboard")
        self.fig_dir = os.path.join(vis_root, "figures")
        self.pc_dir = os.path.join(vis_root, "pointclouds")
        _ensure_dir(self.tb_dir)
        _ensure_dir(self.fig_dir)
        _ensure_dir(self.pc_dir)

        self.writer = None
        if self.enable_tb:
            try:
                self.writer = SummaryWriter(log_dir=self.tb_dir)
            except Exception as e:  # pragma: no cover
                warnings.warn("TensorBoard disabled: %s" % e)
                self.enable_tb = False

        self.history = defaultdict(list)
        self.global_step = 0

    def ingest_metrics_history_json(self, path):
        """
        Load a prior ``metrics_history.json`` into ``self.history`` so a resumed run
        appends new epochs instead of replacing the file with only new data.
        Returns True if a non-empty file was loaded.
        """
        if not path or not os.path.isfile(path):
            return False
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except (OSError, ValueError, TypeError):
            return False
        if not isinstance(data, dict):
            return False
        ok = False
        for k, v in data.items():
            if isinstance(v, list) and len(v) > 0:
                self.history[k] = list(v)
                ok = True
        return ok

    def close(self):
        self._flush_history_json()
        self._write_html_index()
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
        if self.wandb_run is not None:
            try:
                self.wandb_run.finish()
            except Exception:
                pass

    def _flush_history_json(self):
        path = os.path.join(self.vis_root, "metrics_history.json")
        with open(path, "w") as f:
            json.dump(dict(self.history), f, indent=2)

    def _write_html_index(self):
        """Static gallery of key PNGs if present."""
        html_path = os.path.join(self.vis_root, "index.html")
        imgs = []
        for name in sorted(os.listdir(self.fig_dir)):
            if name.lower().endswith(".png"):
                imgs.append('<p><img src="figures/%s" style="max-width:900px"/></p><div>%s</div>' % (name, name))
        body = "\n".join(imgs) if imgs else "<p>No figures yet.</p>"
        content = (
            "<!DOCTYPE html><html><head><meta charset=utf-8><title>ms_dgcnn_s3dis vis</title></head>"
            "<body><h1>Visualization gallery</h1>%s</body></html>" % body
        )
        with open(html_path, "w") as f:
            f.write(content)

    def _wandb(self, payload):
        if self.wandb_run is None:
            return
        try:
            self.wandb_run.log(payload)
        except Exception:
            pass

    def log_scalar_epoch(self, tag, value, epoch):
        if self.writer is not None:
            self.writer.add_scalar(tag, float(value), epoch)
            self.writer.flush()
        self._wandb({tag.replace("/", "_"): float(value)})

    def log_batch_train(self, loss, split="train"):
        """Call from training loop every N batches for dense TensorBoard."""
        if self.writer is None:
            return
        tag = "%s/loss_batch" % split
        self.writer.add_scalar(tag, float(loss), self.global_step)
        self.global_step += 1

    def log_grad_norm(self, model, step_name="train"):
        """L2 norm of all gradients (unwrap DataParallel)."""
        m = model.module if hasattr(model, "module") else model
        sq = 0.0
        for p in m.parameters():
            if p.grad is not None:
                g = p.grad.data
                sq += float(g.pow(2).sum().item())
        norm = np.sqrt(sq)
        if self.writer is not None:
            self.writer.add_scalar("%s/grad_norm_global" % step_name, norm, self.global_step)
        self._wandb({"%s/grad_norm" % step_name: norm})

    def log_model_histograms(self, model, epoch, tag_prefix="model"):
        """Histogram of parameter values (sample of tensors to avoid huge TB)."""
        if self.writer is None:
            return
        m = model.module if hasattr(model, "module") else model
        count = 0
        for name, p in m.named_parameters():
            if p.requires_grad and p.numel() > 0 and count < 24:
                self.writer.add_histogram("%s/%s" % (tag_prefix, name.replace(".", "/")), p.data, epoch)
                count += 1

    def log_epoch(
        self,
        epoch,
        lr,
        train_loss,
        train_acc,
        train_balanced_acc,
        train_miou,
        train_iou_per_class,
        test_loss,
        test_acc,
        test_balanced_acc,
        test_miou,
        test_iou_per_class,
        is_best,
        mean_pred_confidence=None,
    ):
        """Scalars + history + TB + wandb."""
        self.history["epoch"].append(int(epoch))
        self.history["lr"].append(float(lr))
        self.history["train_loss"].append(float(train_loss))
        self.history["train_acc"].append(float(train_acc))
        self.history["train_balanced_acc"].append(float(train_balanced_acc))
        self.history["train_miou"].append(float(train_miou))
        self.history["test_loss"].append(float(test_loss))
        self.history["test_acc"].append(float(test_acc))
        self.history["test_balanced_acc"].append(float(test_balanced_acc))
        self.history["test_miou"].append(float(test_miou))
        self.history["test_iou_per_class"].append([float(x) for x in np.nan_to_num(test_iou_per_class).tolist()])
        self.history["train_iou_per_class"].append([float(x) for x in np.nan_to_num(train_iou_per_class).tolist()])
        self.history["is_best"].append(bool(is_best))
        self._flush_history_json()

        payload = {
            "epoch": epoch,
            "lr": lr,
            "train/loss": train_loss,
            "train/acc": train_acc,
            "train/balanced_acc": train_balanced_acc,
            "train/mIoU": train_miou,
            "test/loss": test_loss,
            "test/acc": test_acc,
            "test/balanced_acc": test_balanced_acc,
            "test/mIoU": test_miou,
            "test/is_best": float(is_best),
        }
        if mean_pred_confidence is not None:
            payload["test/mean_max_prob"] = float(mean_pred_confidence)
        self._wandb(payload)

        if self.writer is not None:
            self.writer.add_scalar("lr", lr, epoch)
            self.writer.add_scalar("train/loss_epoch", train_loss, epoch)
            self.writer.add_scalar("train/acc", train_acc, epoch)
            self.writer.add_scalar("train/balanced_acc", train_balanced_acc, epoch)
            self.writer.add_scalar("train/mIoU", train_miou, epoch)
            self.writer.add_scalar("test/loss_epoch", test_loss, epoch)
            self.writer.add_scalar("test/acc", test_acc, epoch)
            self.writer.add_scalar("test/balanced_acc", test_balanced_acc, epoch)
            self.writer.add_scalar("test/mIoU", test_miou, epoch)
            self.writer.add_scalar("test/best_flag", float(is_best), epoch)
            if mean_pred_confidence is not None:
                self.writer.add_scalar("test/mean_max_prob", mean_pred_confidence, epoch)
            for c, name in enumerate(S3DIS_CLASS_NAMES):
                self.writer.add_scalar("train/IoU_%s" % name, train_iou_per_class[c], epoch)
                self.writer.add_scalar("test/IoU_%s" % name, test_iou_per_class[c], epoch)
            self.writer.flush()

        if self.enable_mpl:
            self._plot_training_curves()
            self._plot_per_class_iou(test_iou_per_class, epoch, split="test")
            self._plot_per_class_iou(train_iou_per_class, epoch, split="train")
            self._plot_lr_curve()
            self._plot_miou_gap(epoch)
        self._write_html_index()

    def log_confusion_and_distributions(
        self, y_true_flat, y_pred_flat, epoch, split="test", title_suffix=""
    ):
        """Confusion matrix (subsampled) + class count bars."""
        y_true_flat = np.asarray(y_true_flat).reshape(-1)
        y_pred_flat = np.asarray(y_pred_flat).reshape(-1)
        n = y_true_flat.shape[0]
        if n == 0:
            return
        if n > self.confusion_max_points:
            rng = np.random.RandomState(epoch + 17)
            idx = rng.choice(n, self.confusion_max_points, replace=False)
            yt = y_true_flat[idx]
            yp = y_pred_flat[idx]
        else:
            yt, yp = y_true_flat, y_pred_flat

        try:
            from sklearn.metrics import confusion_matrix
        except Exception:
            return

        cm = confusion_matrix(yt, yp, labels=list(range(self.num_classes)))
        cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

        if self.writer is not None:
            cm_chw = torch.from_numpy(cm_norm.astype(np.float32)).unsqueeze(0)
            self.writer.add_image("%s/confusion_norm" % split, cm_chw, epoch, dataformats="CHW")

        if self.enable_mpl:
            self._plot_confusion(cm, epoch, split + title_suffix, normalize=False)
            self._plot_confusion(cm, epoch, split + title_suffix + "_norm", normalize=True)
            self._plot_class_counts(y_true_flat, y_pred_flat, epoch, split)
        self._write_html_index()

    def log_prediction_histogram(self, logits_or_probs, epoch, split="test"):
        """Histogram of argmax class indices on a tensor slice (B,N,C)."""
        if self.writer is None:
            return
        if logits_or_probs.dim() != 3:
            return
        probs = torch.softmax(logits_or_probs, dim=-1)
        pred = probs.argmax(dim=-1).reshape(-1).float()
        self.writer.add_histogram("%s/predicted_class_index" % split, pred, epoch)
        maxp, _ = probs.max(dim=-1)
        self.writer.add_histogram("%s/max_probability" % split, maxp.reshape(-1), epoch)

    def log_bev_scatter(self, data_b9n, labels_np, epoch, split, tag, max_points=16384):
        """Bird's-eye (X–Y) scatter, RGB = semantic color (subsampled)."""
        if not self.enable_mpl:
            return
        if isinstance(data_b9n, torch.Tensor):
            data_b9n = data_b9n.detach().cpu().numpy()
        if isinstance(labels_np, torch.Tensor):
            labels_np = labels_np.detach().cpu().numpy()
        xyz = data_b9n[0, :3, :].T
        lab = labels_np[0]
        n = xyz.shape[0]
        if n > max_points:
            rng = np.random.RandomState(epoch + 33)
            idx = rng.choice(n, max_points, replace=False)
            xyz = xyz[idx]
            lab = lab[idx]
        rgb = labels_to_colors(lab).astype(np.float64) / 255.0
        fig, ax = plt.subplots(figsize=(6.5, 6.5))
        ax.scatter(xyz[:, 0], xyz[:, 1], c=rgb, s=2.0, marker="o", linewidths=0, alpha=0.92)
        ax.set_aspect("equal")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_title("BEV %s / %s (epoch %d)" % (split, tag, epoch))
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        safe = (split + "_" + tag).replace(" ", "_").replace("/", "_")
        plt.savefig(os.path.join(self.fig_dir, "bev_%s_epoch%04d.png" % (safe, epoch)), dpi=140)
        plt.close(fig)

    def save_batch_pointclouds(self, data_b9n, seg_bn, pred_bn, epoch, split="train", max_samples=2):
        """
        data_b9n: (B, 9, N) numpy or tensor — xyz in channels 0–2 (local coords as in HDF5).
        seg_bn, pred_bn: (B, N) int labels.
        """
        if not self.enable_pc:
            return
        if isinstance(data_b9n, torch.Tensor):
            data_b9n = data_b9n.detach().cpu().numpy()
        if isinstance(seg_bn, torch.Tensor):
            seg_bn = seg_bn.detach().cpu().numpy()
        if isinstance(pred_bn, torch.Tensor):
            pred_bn = pred_bn.detach().cpu().numpy()
        B = min(max_samples, data_b9n.shape[0])
        sub = self.pointcloud_subsample
        for b in range(B):
            xyz = data_b9n[b, :3, :].T.astype(np.float64)
            n = xyz.shape[0]
            if n > sub:
                rng = np.random.RandomState(epoch * 100 + b)
                idx = rng.choice(n, sub, replace=False)
                xyz = xyz[idx]
                sg = seg_bn[b, idx]
                pr = pred_bn[b, idx]
            else:
                sg = seg_bn[b]
                pr = pred_bn[b]
            base = os.path.join(self.pc_dir, "epoch_%04d_%s_sample%d" % (epoch, split, b))
            write_ascii_ply_xyz_rgb(base + "_gt.ply", xyz, labels_to_colors(sg))
            write_ascii_ply_xyz_rgb(base + "_pred.ply", xyz, labels_to_colors(pr))
            err = (sg != pr).astype(np.uint8)
            err_rgb = np.stack([err * 255, (1 - err) * 200, err * 80], axis=1).astype(np.uint8)
            write_ascii_ply_xyz_rgb(base + "_errors.ply", xyz, err_rgb)

    def _plot_training_curves(self):
        if len(self.history["epoch"]) < 1:
            return
        ep = np.array(self.history["epoch"])
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        axes[0, 0].plot(ep, self.history["train_loss"], label="train")
        axes[0, 0].plot(ep, self.history["test_loss"], label="test")
        axes[0, 0].set_title("Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 1].plot(ep, self.history["train_miou"], label="train mIoU")
        axes[0, 1].plot(ep, self.history["test_miou"], label="test mIoU")
        axes[0, 1].set_title("mIoU")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[1, 0].plot(ep, self.history["train_acc"], label="train acc")
        axes[1, 0].plot(ep, self.history["test_acc"], label="test acc")
        axes[1, 0].plot(ep, self.history["train_balanced_acc"], label="train bal acc")
        axes[1, 0].plot(ep, self.history["test_balanced_acc"], label="test bal acc")
        axes[1, 0].set_title("Accuracy")
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 1].plot(ep, self.history["lr"], color="green")
        axes[1, 1].set_title("Learning rate")
        axes[1, 1].set_yscale("log")
        axes[1, 1].grid(True, alpha=0.3)
        plt.tight_layout()
        path = os.path.join(self.fig_dir, "curves_overview.png")
        plt.savefig(path, dpi=150)
        plt.close(fig)

    def _plot_lr_curve(self):
        if len(self.history["lr"]) < 2:
            return
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(self.history["epoch"], self.history["lr"])
        ax.set_xlabel("epoch")
        ax.set_ylabel("lr")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.fig_dir, "lr_curve.png"), dpi=120)
        plt.close(fig)

    def _plot_miou_gap(self, epoch):
        """Train vs test mIoU gap (overfitting indicator)."""
        if len(self.history["train_miou"]) < 1:
            return
        fig, ax = plt.subplots(figsize=(7, 4))
        ep = np.array(self.history["epoch"])
        tr = np.array(self.history["train_miou"])
        te = np.array(self.history["test_miou"])
        ax.plot(ep, tr - te, color="purple", label="train mIoU - test mIoU")
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xlabel("epoch")
        ax.set_ylabel("gap")
        ax.set_title("mIoU generalization gap (epoch %d)" % epoch)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.fig_dir, "miou_gap.png"), dpi=120)
        plt.close(fig)

    def _plot_per_class_iou(self, iou_per_class, epoch, split="test"):
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(self.num_classes)
        vals = np.nan_to_num(np.array(iou_per_class, dtype=np.float64))
        colors = plt.cm.viridis(vals / (vals.max() + 1e-8))
        ax.bar(x, vals, color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels(S3DIS_CLASS_NAMES, rotation=45, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("IoU")
        ax.set_title("%s per-class IoU (epoch %d)" % (split, epoch))
        ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.fig_dir, "iou_bar_%s_epoch%04d.png" % (split, epoch)), dpi=130)
        plt.close(fig)

    def _plot_confusion(self, cm, epoch, name_tag, normalize=False):
        fig, ax = plt.subplots(figsize=(10, 8))
        if normalize:
            disp = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
            title = "Normalized confusion (%s) epoch %d" % (name_tag, epoch)
            im = ax.imshow(disp, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
        else:
            disp = cm
            title = "Confusion counts (%s) epoch %d" % (name_tag, epoch)
            im = ax.imshow(disp, interpolation="nearest", cmap="Oranges")
        ax.set_title(title)
        ticks = np.arange(self.num_classes)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(S3DIS_CLASS_NAMES, rotation=45, ha="right")
        ax.set_yticklabels(S3DIS_CLASS_NAMES)
        ax.set_ylabel("True")
        ax.set_xlabel("Pred")
        plt.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout()
        safe = name_tag.replace(" ", "_").replace("/", "_")
        plt.savefig(os.path.join(self.fig_dir, "confusion_%s_epoch%04d.png" % (safe, epoch)), dpi=140)
        plt.close(fig)

    def _plot_class_counts(self, y_true_flat, y_pred_flat, epoch, split):
        n = y_true_flat.shape[0]
        if n > self.confusion_max_points:
            rng = np.random.RandomState(epoch + 91)
            idx = rng.choice(n, self.confusion_max_points, replace=False)
            y_true_flat = y_true_flat[idx]
            y_pred_flat = y_pred_flat[idx]
        gt_counts = np.bincount(y_true_flat.astype(np.int64), minlength=self.num_classes)
        pr_counts = np.bincount(y_pred_flat.astype(np.int64), minlength=self.num_classes)
        x = np.arange(self.num_classes)
        w = 0.35
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(x - w / 2, gt_counts, width=w, label="GT count")
        ax.bar(x + w / 2, pr_counts, width=w, label="Pred count")
        ax.set_xticks(x)
        ax.set_xticklabels(S3DIS_CLASS_NAMES, rotation=45, ha="right")
        ax.legend()
        ax.set_title("%s class histogram (epoch %d)" % (split, epoch))
        ax.set_ylabel("pixels")
        plt.tight_layout()
        plt.savefig(os.path.join(self.fig_dir, "class_hist_%s_epoch%04d.png" % (split, epoch)), dpi=130)
        plt.close(fig)


def try_init_wandb(project, name, config_dict):
    """Return run object or None if wandb not installed / disabled."""
    if not project:
        return None
    try:
        import wandb

        safe_cfg = {}
        for k, v in config_dict.items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                safe_cfg[k] = v
            else:
                safe_cfg[k] = repr(v)
        run = wandb.init(project=project, name=name or None, config=safe_cfg)
        return run
    except Exception:
        return None
