"""Minimal HDF5 helpers for S3DIS prep (from DGCNN prepare_data; ply/modelnet code omitted)."""

import h5py
import numpy as np


def save_h5(h5_filename, data, label, data_dtype="float32", label_dtype="uint8"):
    with h5py.File(h5_filename, "w") as h5_fout:
        h5_fout.create_dataset("data", data=data, compression="gzip", compression_opts=4, dtype=data_dtype)
        h5_fout.create_dataset("label", data=label, compression="gzip", compression_opts=1, dtype=label_dtype)
