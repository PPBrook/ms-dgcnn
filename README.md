# ms_dgcnn_s3dis

独立项目：在 **S3DIS** 上做点云语义分割，网络为 **多尺度动态图卷积（MSG + DGCNN）** 思路——边卷积与整体结构参考 Dynamic Graph CNN（点云上的 kNN 图与 EdgeConv），多尺度分支与融合参考 PointNet++ MSG（并行多个邻域尺度再拼接、1×1 融合）。**不依赖** `dgcnn.pytorch-master` 或 `Pointnet_Pointnet2_pytorch-master` 源码路径；仅需按相同协议准备 HDF5 数据。

多尺度 **K 固定为 16、20、32**。

## 环境

```bash
cd ms_dgcnn_s3dis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 数据目录

将 Stanford Indoor 语义分割 HDF5 放在本项目的 `data/` 下，例如：

```
data/
  indoor3d_sem_seg_hdf5_data/
    all_files.txt
    room_filelist.txt
    .../*.h5
  indoor3d_sem_seg_hdf5_data_test/
    all_files.txt
    room_filelist.txt
    .../*.h5
```

**仅用本仓库**从对齐版 S3DIS 生成测试 HDF5：见 **`prepare_data/README.md`**（`collect_indoor3d_data.py` → `gen_indoor3d_h5.py`）。训练用 `indoor3d_sem_seg_hdf5_data/` 需单独下载 **`indoor3d_sem_seg_hdf5_data.zip`** 解压到 `data/`；旧 Stanford 直链常失效，**可用 Hugging Face 镜像 `cminst/S3DIS`**（步骤见 `prepare_data/README.md`）。

数据也可放在其他路径，训练时用 `--data_root` 指定（需同时包含上述两个子目录）。

## 训练与评估

```bash
# 以 Area 5 为测试集，数据在 ./data
python train.py --test_area 5

# 自定义数据根目录
python train.py --data_root /path/to/parent/of/indoor3d_sem_seg_hdf5_data --test_area 5

# 仅评估（需已有 outputs/<exp_name>/models/model_<area>.t7）
python train.py --eval --test_area 5 --model_root outputs/ms_dgcnn_s3dis/models

# CUDA 显存不足：kNN 已默认按「点数条带」计算（MS_DGCNN_KNN_N_CHUNK，默认 256），训练默认开 gradient checkpoint（MS_DGCNN_CHECKPOINT=1）
# 仍爆：减小 batch 或把 MS_DGCNN_KNN_N_CHUNK 改为 128
# MS_DGCNN_CHECKPOINT=0 python train.py ...   # 关掉 checkpoint（更吃显存、略快）
```

日志与权重：`outputs/<exp_name>/run.log`、`outputs/<exp_name>/models/model_<test_area>.t7`。

## 可视化（默认开启）

训练时写入 `outputs/<exp_name>/vis/`，主要包括：

| 内容 | 说明 |
|------|------|
| `tensorboard/` | 标量：lr、train/test loss 与 mIoU、各类 IoU、best 标记、预测最大概率；按步记录 train batch loss；归一化混淆矩阵图；权重直方图（每 `vis_histogram_every` epoch）；预测类别 / max-prob 直方图 |
| `figures/` | 训练曲线总览、学习率曲线、train/test 每类 IoU 柱状图、混淆矩阵（计数 + 归一化）、GT vs 预测类别频次对比、train−test mIoU 差（过拟合指示）、XY 鸟瞰语义着色散点（默认每 `--vis_bev_every` epoch） |
| `pointclouds/` | 每个 epoch 末批样本的 ASCII PLY：`pred` / `gt` / `errors`（红=错分） |
| `metrics_history.json` | 各 epoch 指标序列，便于外部分析 |
| `index.html` | 静态图库，浏览器打开可浏览 `figures/*.png` |

查看 TensorBoard：

```bash
tensorboard --logdir outputs/<exp_name>/vis/tensorboard
```

关闭部分功能示例：

```bash
python train.py --test_area 5 --no_pointcloud_vis
python train.py --test_area 5 --disable_vis
```

启用 [Weights & Biases](https://wandb.ai)（需 `pip install wandb` 并登录）：

```bash
python train.py --wandb_project ms-dgcnn-s3dis --wandb_run_name area5_run1
```

## 代码结构

| 路径 | 说明 |
|------|------|
| `train.py` | 训练 / 测试入口 |
| `ms_dgcnn_s3dis/data.py` | S3DIS HDF5 `Dataset` |
| `ms_dgcnn_s3dis/model.py` | kNN、图特征、多尺度 DGCNN |
| `ms_dgcnn_s3dis/utils.py` | 交叉熵、日志、mIoU |
| `ms_dgcnn_s3dis/visualization.py` | TensorBoard / Matplotlib / PLY / wandb |
| `prepare_data/` | 从对齐版 S3DIS 生成 `stanford_indoor3d` 与 `indoor3d_sem_seg_hdf5_data_test`（见该目录 `README.md`） |

运行前请将当前工作目录设为项目根目录（与 `train.py` 同级），以便默认 `data/` 与 `outputs/` 路径正确。

## 论文级对比（与 DGCNN / PointNet++）

多折、多 seed、与基线公平对齐的流程说明见 **`docs/paper_comparison.md`**；本仓库多 seed 批量训练示例：`bash scripts/run_multi_seed_ms_dgcnn.sh <test_area> [seed ...]`。
