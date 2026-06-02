#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Aggregate S3DIS aligned Annotations -> stanford_indoor3d/*.npy (XYZRGBL per room).

Place unzipped Stanford3dDataset_v1.2_Aligned_Version under:
  <project_root>/data/Stanford3dDataset_v1.2_Aligned_Version/

Run from anywhere:
  python prepare_data/collect_indoor3d_data.py
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_PATH = os.path.join(ROOT_DIR, "data", "Stanford3dDataset_v1.2_Aligned_Version")

sys.path.insert(0, BASE_DIR)
import indoor3d_util  # noqa: E402

anno_paths = [line.rstrip() for line in open(os.path.join(BASE_DIR, "meta", "anno_paths.txt"))]
anno_paths = [os.path.join(DATA_PATH, p) for p in anno_paths]

output_folder = os.path.join(ROOT_DIR, "data", "stanford_indoor3d")
os.makedirs(output_folder, exist_ok=True)

# Known typo in official Area_5/hallway_6 ceiling file (original DGCNN fix).
revise_file = os.path.join(DATA_PATH, "Area_5", "hallway_6", "Annotations", "ceiling_1.txt")
if os.path.isfile(revise_file):
    with open(revise_file, "r") as f:
        data = f.read()
    if len(data) > 5545348:
        data = data[:5545347] + " " + data[5545348:]
        with open(revise_file, "w") as f:
            f.write(data)
else:
    print("Note: skip ceiling_1.txt fix (file not found):", revise_file)

for anno_path in anno_paths:
    print(anno_path)
    try:
        elements = anno_path.split(os.sep)
        out_filename = elements[-3] + "_" + elements[-2] + ".npy"
        indoor3d_util.collect_point_label(anno_path, os.path.join(output_folder, out_filename), "numpy")
    except Exception as e:
        print(anno_path, "ERROR:", e)

print("Done. Output:", output_folder)
