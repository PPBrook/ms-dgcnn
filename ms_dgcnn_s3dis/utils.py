"""Loss, logging, IoU."""

import os

import numpy as np
import torch
import torch.nn.functional as F


def cal_loss(pred, gold, smoothing=False, ignore_index=255):
    gold = gold.contiguous().view(-1)
    if smoothing:
        eps = 0.2
        n_class = pred.size(1)
        one_hot = torch.zeros_like(pred).scatter(1, gold.view(-1, 1), 1)
        one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (n_class - 1)
        log_prb = F.log_softmax(pred, dim=1)
        return -(one_hot * log_prb).sum(dim=1).mean()
    return F.cross_entropy(pred, gold, reduction="mean", ignore_index=ignore_index)


class IOStream:
    def __init__(self, path):
        self.f = open(path, "a")

    def cprint(self, text):
        print(text)
        self.f.write(text + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def calculate_sem_iou(pred_np, seg_np, num_classes=13):
    i_all = np.zeros(num_classes)
    u_all = np.zeros(num_classes)
    for sem_idx in range(seg_np.shape[0]):
        for sem in range(num_classes):
            inter = np.sum(np.logical_and(pred_np[sem_idx] == sem, seg_np[sem_idx] == sem))
            union = np.sum(np.logical_or(pred_np[sem_idx] == sem, seg_np[sem_idx] == sem))
            i_all[sem] += inter
            u_all[sem] += union
    return i_all / u_all


def init_output_dir(project_root, exp_name):
    root = os.path.join(project_root, "outputs", exp_name)
    os.makedirs(os.path.join(root, "models"), exist_ok=True)
    os.makedirs(os.path.join(root, "vis"), exist_ok=True)
    return root
