"""S3DIS HDF5 loader (format compatible with Stanford indoor3d HDF5 pipeline)."""

import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def load_data_semseg(partition, test_area, data_dir):
    """
    Load S3DIS room blocks from HDF5.

    Parameters
    ----------
    partition : 'train' | 'test'
    test_area : str, e.g. '5' for Area_5 as test fold
    data_dir : str
        Directory that contains ``indoor3d_sem_seg_hdf5_data/`` and
        ``indoor3d_sem_seg_hdf5_data_test/`` (each with ``all_files.txt``,
        ``room_filelist.txt``, and referenced ``.h5`` files).
    """
    sub = "indoor3d_sem_seg_hdf5_data" if partition == "train" else "indoor3d_sem_seg_hdf5_data_test"
    split_dir = os.path.join(data_dir, sub)
    all_files_path = os.path.join(split_dir, "all_files.txt")
    room_filelist_path = os.path.join(split_dir, "room_filelist.txt")
    if not os.path.isfile(all_files_path):
        raise FileNotFoundError(
            "Expected HDF5 listing at %s. Prepare data under data_dir (see README)." % all_files_path
        )
    with open(all_files_path) as f:
        all_files = [line.rstrip() for line in f]
    with open(room_filelist_path) as f:
        room_filelist = [line.rstrip() for line in f]
    data_batchlist, label_batchlist = [], []
    for rel in all_files:
        path = os.path.join(data_dir, rel)
        with h5py.File(path, "r") as hf:
            data_batchlist.append(hf["data"][:])
            label_batchlist.append(hf["label"][:])
    data_batches = np.concatenate(data_batchlist, 0)
    seg_batches = np.concatenate(label_batchlist, 0)
    test_area_name = "Area_" + str(test_area)
    train_idxs, test_idxs = [], []
    for i, room_name in enumerate(room_filelist):
        if test_area_name in room_name:
            test_idxs.append(i)
        else:
            train_idxs.append(i)
    if partition == "train":
        return data_batches[train_idxs, ...], seg_batches[train_idxs, ...]
    return data_batches[test_idxs, ...], seg_batches[test_idxs, ...]


class S3DIS(Dataset):
    """Blocks with 9-D channels (xyz + rgb + normalized xyz), 13 semantic classes."""

    def __init__(self, num_points=4096, partition="train", test_area="1", data_dir=None):
        if data_dir is None:
            raise ValueError("data_dir is required (path to .../data containing HDF5 trees).")
        self.data, self.seg = load_data_semseg(partition, test_area, data_dir)
        self.num_points = num_points
        self.partition = partition

    def __getitem__(self, item):
        pointcloud = self.data[item][: self.num_points]
        seg = self.seg[item][: self.num_points]
        if self.partition == "train":
            indices = list(range(pointcloud.shape[0]))
            np.random.shuffle(indices)
            pointcloud = pointcloud[indices]
            seg = seg[indices]
        seg = torch.LongTensor(seg)
        return pointcloud, seg

    def __len__(self):
        return self.data.shape[0]
