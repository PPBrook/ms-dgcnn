# S3DIS 数据准备（仅本仓库）

将 **Stanford3dDataset_v1.2_Aligned_Version** 转为 `train.py` 所需的 HDF5 目录。

## 1. 放置原始数据

解压 zip，使本仓库下存在：

```
data/Stanford3dDataset_v1.2_Aligned_Version/
  Area_1/
  Area_2/
  ...
```

## 2. 生成房间级 `.npy`

在**项目根目录** `ms_dgcnn_s3dis/` 执行：

```bash
python prepare_data/collect_indoor3d_data.py
```

得到：`data/stanford_indoor3d/Area_x_room_y.npy`。

## 3. 生成测试 HDF5

仍在项目根目录：

```bash
python prepare_data/gen_indoor3d_h5.py
```

得到：`data/indoor3d_sem_seg_hdf5_data_test/`（含 `all_files.txt`、`room_filelist.txt`、`ply_data_all_*.h5`）。

**检查测试集是否完整可用**（路径、HDF5 键、形状、`room_filelist` 行数与样本数一致、六个 Area 能否被 `load_data_semseg` 加载）：

```bash
python prepare_data/verify_test_h5.py
# 或
python prepare_data/verify_test_h5.py --data_root /path/to/parent/of/indoor3d_sem_seg_hdf5_data_test
```

末尾打印 `OK` 即表示与 `train.py` 使用的数据加载逻辑一致。

## 4. 训练 HDF5

训练集体积大，使用**已切好的 HDF5 压缩包** `indoor3d_sem_seg_hdf5_data.zip`（解压后目录名一般为 `indoor3d_sem_seg_hdf5_data`）。

**旧链接（很多教程里写的）已常失效，不要用：**

`https://shapenet.cs.stanford.edu/media/indoor3d_sem_seg_hdf5_data.zip`

**可用镜像（推荐）：** Hugging Face 数据集 **`cminst/S3DIS`** 里带有同名文件。

- 网页：打开 [cminst/S3DIS 文件列表](https://huggingface.co/datasets/cminst/S3DIS/tree/main)，下载 **`indoor3d_sem_seg_hdf5_data.zip`**（约 1.6GB，走 Git LFS）。
- 命令行（需已安装 [huggingface_hub](https://huggingface.co/docs/huggingface_hub/installation)）：

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download cminst/S3DIS indoor3d_sem_seg_hdf5_data.zip --local-dir ./downloads
# 解压后将 indoor3d_sem_seg_hdf5_data 文件夹挪到本仓库 data/ 下
unzip ./downloads/indoor3d_sem_seg_hdf5_data.zip -d ./downloads
mv ./downloads/indoor3d_sem_seg_hdf5_data /path/to/ms_dgcnn_s3dis/data/
```

解压后本仓库中应为：

```
data/indoor3d_sem_seg_hdf5_data/
    all_files.txt
    room_filelist.txt
    .../*.h5
```

若其他镜像也失效，可在 GitHub 搜 `indoor3d_sem_seg_hdf5_data` 看社区是否另有网盘备份。

## 5. 训练

```bash
python train.py --test_area 5
```

脚本来源：基于 [dgcnn.pytorch](https://github.com/WangYueFt/dgcnn.pytorch) 的 `prepare_data` 整理，路径已改为以本仓库 `data/` 为根。
