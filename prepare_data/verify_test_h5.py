#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Verify indoor3d_sem_seg_hdf5_data_test is complete and compatible with ms_dgcnn_s3dis.

Run from project root:
  python prepare_data/verify_test_h5.py
  python prepare_data/verify_test_h5.py --data_root /path/to/data
"""
from __future__ import print_function

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import h5py
import numpy as np


def main():
    p = argparse.ArgumentParser(description="Verify S3DIS test HDF5 tree")
    p.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Directory containing indoor3d_sem_seg_hdf5_data_test/ (default: <repo>/data)",
    )
    args = p.parse_args()
    data_root = args.data_root or os.path.join(ROOT, "data")
    test_sub = os.path.join(data_root, "indoor3d_sem_seg_hdf5_data_test")
    all_files_p = os.path.join(test_sub, "all_files.txt")
    room_p = os.path.join(test_sub, "room_filelist.txt")

    print("data_root:", data_root)
    print("test dir :", test_sub)

    errs = []
    if not os.path.isdir(test_sub):
        errs.append("missing directory: %s" % test_sub)
    if not os.path.isfile(all_files_p):
        errs.append("missing: %s" % all_files_p)
    if not os.path.isfile(room_p):
        errs.append("missing: %s" % room_p)
    if errs:
        print("FAIL\n - " + "\n - ".join(errs))
        sys.exit(1)

    with open(all_files_p) as f:
        all_files = [ln.rstrip() for ln in f if ln.strip()]
    with open(room_p) as f:
        rooms = [ln.rstrip() for ln in f if ln.strip()]

    if not all_files:
        print("FAIL: all_files.txt is empty — no .h5 listed. Re-run prepare_data/gen_indoor3d_h5.py after collect.")
        sys.exit(1)

    print("all_files.txt lines:", len(all_files))
    print("room_filelist.txt lines:", len(rooms))

    total_rows = 0
    for rel in all_files:
        path = os.path.join(data_root, rel)
        if not os.path.isfile(path):
            errs.append("h5 missing: %s" % path)
            continue
        try:
            with h5py.File(path, "r") as hf:
                if "data" not in hf or "label" not in hf:
                    errs.append("%s: need datasets 'data' and 'label'" % path)
                    continue
                d = hf["data"]
                lb = hf["label"]
                if len(d.shape) != 3 or d.shape[-1] != 9:
                    errs.append("%s: data shape %s (expect N,B,9)" % (path, d.shape))
                if len(lb.shape) != 2:
                    errs.append("%s: label shape %s (expect N,B)" % (path, lb.shape))
                if d.shape[0] != lb.shape[0] or d.shape[1] != lb.shape[1]:
                    errs.append("%s: data/label batch mismatch %s vs %s" % (path, d.shape, lb.shape))
                total_rows += d.shape[0]
        except Exception as e:
            errs.append("%s: %s" % (path, e))

    if total_rows != len(rooms):
        errs.append(
            "room_filelist length (%d) != total HDF5 rows (%d); gen_indoor3d_h5 may be incomplete."
            % (len(rooms), total_rows)
        )

    if errs:
        print("FAIL")
        for e in errs:
            print(" -", e)
        sys.exit(1)

    print("HDF5 files OK, total samples (rows):", total_rows)

    # Same loader as training code
    from ms_dgcnn_s3dis.data import load_data_semseg

    for a in ("1", "2", "3", "4", "5", "6"):
        dt, sg = load_data_semseg("test", a, data_root)
        if dt.shape[0] == 0:
            errs.append("test Area_%s: zero samples (check room_filelist paths contain Area_%s)" % (a, a))
            continue
        if dt.shape[-1] != 9:
            errs.append("test Area_%s: last dim != 9: %s" % (a, dt.shape))
        smin, smax = int(sg.min()), int(sg.max())
        if smin < 0 or smax > 12:
            errs.append("test Area_%s: label range [%d,%d] (expect in 0..12)" % (a, smin, smax))
        print("  Area_%s test: %d blocks, label in [%d,%d]" % (a, dt.shape[0], smin, smax))

    if errs:
        print("FAIL")
        for e in errs:
            print(" -", e)
        sys.exit(1)

    print("OK — test HDF5 tree matches ms_dgcnn_s3dis.data.load_data_semseg for all areas.")


if __name__ == "__main__":
    main()
