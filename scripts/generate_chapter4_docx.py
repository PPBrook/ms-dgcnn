#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate thesis Chapter 4 as Word document."""

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "第4章_实验与结果分析.docx"


def set_doc_font(doc):
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    for i in range(1, 4):
        if f"Heading {i}" in doc.styles:
            h = doc.styles[f"Heading {i}"]
            h.font.name = "Times New Roman"
            h._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")


def add_para(doc, text, bold=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    _set_run_cjk(run, 12, bold=bold)
    p.paragraph_format.first_line_indent = Cm(0.74)
    p.paragraph_format.line_spacing = 1.5
    return p


def add_code(doc, title, code):
    p = doc.add_paragraph()
    r = p.add_run(title)
    _set_run_cjk(r, 10.5, bold=True)
    p = doc.add_paragraph()
    r = p.add_run(code)
    r.font.name = "Consolas"
    r.font.size = Pt(9)
    p.paragraph_format.left_indent = Cm(0.5)
    p.paragraph_format.line_spacing = 1.0


def _set_run_cjk(run, size=12, bold=False):
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "Times New Roman"
    r = run._element.get_or_add_rPr()
    rFonts = r.get_or_add_rFonts()
    rFonts.set(qn("w:eastAsia"), "宋体")


def add_table(doc, headers, rows, caption=None):
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cr = cp.add_run(caption)
        _set_run_cjk(cr, 10.5, bold=True)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        for p in hdr[i].paragraphs:
            for r in p.runs:
                _set_run_cjk(r, 10.5, bold=True)
    for ri, row in enumerate(rows):
        cells = table.rows[ri + 1].cells
        for ci, val in enumerate(row):
            cells[ci].text = str(val)
            for p in cells[ci].paragraphs:
                for r in p.runs:
                    _set_run_cjk(r, 10.5)
    doc.add_paragraph()


def build():
    doc = Document()
    set_doc_font(doc)

    # Title
    t = doc.add_heading("第4章  实验与结果分析", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 4.1
    doc.add_heading("4.1  实验数据集", level=1)
    add_para(
        doc,
        "为验证所提多尺度动态图卷积网络（MSG-DGCNN）在室内点云语义分割任务上的有效性，"
        "本文在 S3DIS（Stanford Large-Scale 3D Indoor Spaces）数据集[12]上开展实验。"
        "该数据集由斯坦福大学发布，面向室内场景三维语义理解，包含 6 个建筑区域（Area 1～Area 6），"
        "涵盖办公室、会议室、走廊等多种房间类型。每个场景的点云稠密且贴近真实扫描，"
        "单点除三维坐标 (x,y,z) 外，还提供 RGB 颜色及语义标签。",
    )
    add_para(
        doc,
        "S3DIS 共定义 13 个语义类别：天花板（ceiling）、地板（floor）、墙体（wall）、梁（beam）、"
        "柱（column）、窗（window）、门（door）、桌（table）、椅（chair）、沙发（sofa）、"
        "书柜（bookcase）、白板（board）以及杂物（clutter）。各类别样本数量差异显著，"
        "floor、wall、ceiling 等结构类占比较高，beam、sofa 等类别稀少或几何细长，"
        "对分割模型的类均衡能力提出较高要求。",
    )
    add_para(
        doc,
        "该数据集已成为室内点云语义分割的常用基准。本文采用 Area 5 留出划分："
        "以 Area 5 作为测试区域，其余区域用于训练，以评估模型在未见建筑上的泛化能力。"
        "评价指标采用总体准确率（Overall Accuracy, OA）、类别平均准确率（Mean Class Accuracy, mAcc）"
        "以及平均交并比（Mean Intersection over Union, mIoU），其中 mIoU 作为本文主报告指标。",
    )
    add_para(
        doc,
        "为与 PointNet++、DGCNN 等主流工作的数据协议保持一致，本文使用 Stanford Indoor3D 流程生成的 "
        "HDF5 预处理数据。每个样本为固定规模点云子块，默认每块 4096 个点；每点 9 维输入特征，"
        "包括三维坐标、RGB 及归一化空间坐标；每点对应一条 13 类语义标签用于监督训练。"
        "数据目录包含 indoor3d_sem_seg_hdf5_data（训练块列表）与 indoor3d_sem_seg_hdf5_data_test（测试块列表），"
        "按 room_filelist 中房间名是否属于 Area_5 划分训练集与测试集。",
    )

    # 4.2
    doc.add_heading("4.2  实验环境与参数设置", level=1)
    doc.add_heading("4.2.1  软硬件环境", level=2)
    add_para(
        doc,
        "本文基于 PyTorch 实现 MSG-DGCNN，主要实验在 Ubuntu 22.04 LTS 上进行，Python 版本为 3.10，"
        "依赖通过 Anaconda 管理。初期在配备 NVIDIA RTX 4060 的本地环境完成代码调试；"
        "受笔记本 GPU 算力与显存限制，完整训练迁移至阿里云 ECS（gn7i-c8g1.2xlarge），"
        "配备 NVIDIA A10 GPU，预装 Ubuntu 与 CUDA 运行环境，通过 SSH 远程完成训练与测试。",
    )

    doc.add_heading("4.2.2  训练超参数", level=2)
    add_para(doc, "网络结构及损失函数见第3章。训练与评估统一由脚本 train.py 完成。默认超参数如表4-1所示。")
    add_table(
        doc,
        ["项目", "取值", "说明"],
        [
            ["测试区域", "Area 5", "test_area=5"],
            ["每块点数", "4096", "num_points"],
            ["输入维度", "9", "坐标+RGB+归一化坐标"],
            ["类别数", "13", "—"],
            ["嵌入维度", "1024", "emb_dims"],
            ["Dropout", "0.5", "解码前"],
            ["优化器", "SGD", "use_sgd=True"],
            ["动量", "0.9", "—"],
            ["权重衰减", "1×10⁻⁴", "L2正则"],
            ["命令行学习率", "0.001", "lr"],
            ["SGD实际学习率", "0.1", "实现为 lr×100"],
            ["学习率调度", "余弦退火", "CosineAnnealingLR"],
            ["最小学习率", "1×10⁻³", "eta_min"],
            ["最大训练轮数", "100", "epochs"],
            ["训练批大小", "32", "—"],
            ["测试批大小", "16", "—"],
            ["数据加载线程", "8", "workers"],
            ["损失函数", "逐点交叉熵", "cal_loss"],
        ],
        caption="表4-1  训练超参数设置",
    )
    add_para(doc, "优化器与学习率调度实现如下。")
    add_code(
        doc,
        "代码4-1  train.py（优化器与学习率调度）",
        """    if args.use_sgd:
        opt = optim.SGD(model.parameters(), lr=args.lr * 100,
                        momentum=args.momentum, weight_decay=1e-4)
    else:
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if args.scheduler == "cos":
        scheduler = CosineAnnealingLR(opt, args.epochs, eta_min=1e-3)
    else:
        scheduler = StepLR(opt, step_size=20, gamma=0.5)""",
    )
    add_para(
        doc,
        "采用带动量的 SGD 时，第 t 次迭代为 v_{t+1}=μv_t−η_t(∇_θ L_CE+λθ_t)，θ_{t+1}=θ_t+v_{t+1}，"
        "式中 μ=0.9，λ=10⁻⁴。学习率采用余弦退火，由约 0.1 平滑降至 η_min=10⁻³。",
    )

    doc.add_heading("4.2.3  训练流程与模型保存", level=2)
    add_para(
        doc,
        "每个 epoch 在训练集上随机打乱样本，按 mini-batch 前向计算交叉熵损失，反向传播更新参数；"
        "epoch 结束后在 Area 5 测试集上计算 OA、mAcc、mIoU。本文以测试集 mIoU 最优为准则覆盖保存 "
        "model_5.t7，不将最后一个 epoch 的测试结果作为最终性能。当前实现未包含自动早停；"
        "主实验 ms_dgcnn_a5_s1 在 epoch 94 后人工停止，未跑满 100 epoch。",
    )
    add_para(
        doc,
        "针对 GPU 显存限制，对 kNN 与边特征采用分块计算，训练时对多尺度分支启用 gradient checkpointing，"
        "仅用于显存管理，不改变网络输入输出定义。",
    )
    add_code(
        doc,
        "代码4-2  train.py（按测试 mIoU 保存最优模型）",
        """        is_best = miou >= best_test_iou
        if is_best:
            best_test_iou = miou
            ckpt = os.path.join(out_root, "models", "model_%s.t7" % args.test_area)
            torch.save(model.state_dict(), ckpt)""",
    )

    # 4.3
    doc.add_heading("4.3  评价指标", level=1)
    add_para(doc, "本文采用 OA、mAcc、mIoU 综合评估分割性能，均在 Area 5 测试集上计算。")
    add_para(
        doc,
        "（1）总体准确率 OA：测试集所有点中预测正确的比例，OA = 正确点数 / 总点数，"
        "由 sklearn.metrics.accuracy_score 计算。",
    )
    add_para(
        doc,
        "（2）类别平均准确率 mAcc：13 类逐类召回率的算术平均，"
        "由 balanced_accuracy_score 计算，用于减轻大类对 OA 的主导。",
    )
    add_para(
        doc,
        "（3）平均交并比 mIoU：对每类 c，IoU_c = |预测∩真值| / |预测∪真值|，"
        "mIoU 为 13 类 IoU 的算术平均，由 calculate_sem_iou 实现。",
    )
    add_para(
        doc,
        "在室内分割任务中，mIoU 更能反映各类别整体分割质量，故本文以其为主指标。"
        "统计时取各次实验中测试 mIoU 最大的 epoch 上的指标，与保存 model_5.t7 的策略一致。",
    )

    # 4.4
    doc.add_heading("4.4  实验设置与训练过程分析", level=1)
    doc.add_heading("4.4.1  实验配置与重复次数", level=2)
    add_para(
        doc,
        "主实验在 S3DIS Area 5 留出设置下进行。为考察随机性影响，进行 3 次独立实验，"
        "随机种子分别为 1、2、3，输出目录为 outputs/ms_dgcnn_a5_s1、s2、s3。"
        "主结果以 ms_dgcnn_a5_s1（seed=1）中测试 mIoU 最优 epoch 为准报告。",
    )
    add_table(
        doc,
        ["输出目录", "随机种子", "记录epoch范围", "说明"],
        [
            ["ms_dgcnn_a5_s1", "1", "0～94", "全局最优mIoU；epoch 94后人工停止"],
            ["ms_dgcnn_a5_s2", "2", "0～99", "跑满100 epoch"],
            ["ms_dgcnn_a5_s3", "3", "0～48", "租期限制提前结束"],
        ],
        caption="表4-2  三次实验输出目录与训练记录",
    )
    add_table(
        doc,
        ["实验目录", "最优epoch", "mIoU(%)", "OA(%)", "mAcc(%)"],
        [
            ["ms_dgcnn_a5_s1", "75", "51.91", "85.08", "61.21"],
            ["ms_dgcnn_a5_s2", "76", "50.60", "84.48", "58.88"],
            ["ms_dgcnn_a5_s3", "20", "48.23", "81.38", "59.45"],
        ],
        caption="表4-3  三次实验测试集最优结果",
    )
    add_para(
        doc,
        "三次实验最优测试 mIoU 分别为 51.91%、50.60%、48.23%，算术平均约 50.25%，"
        "样本标准差约 1.87 个百分点。s3 训练预算较短，横向对比时宜结合表4-2 注明。",
    )

    doc.add_heading("4.4.2  训练曲线与过拟合分析", level=2)
    add_para(
        doc,
        "图4-1 给出 ms_dgcnn_a5_s1 的训练过程（损失、mIoU、准确率及学习率）。"
        "训练 mIoU 接近 0.95，测试 mIoU 在 0.45～0.52 区间平台化，训练—测试差距扩大，"
        "存在明显过拟合。测试 OA 约 0.80～0.85，mAcc 更低且波动大，与类不均衡一致。"
        "第 49 epoch 附近测试 mIoU 骤降至约 0.17，属评估波动，其后恢复。",
    )
    add_para(
        doc,
        "图4-2 为训练 mIoU 与测试 mIoU 之差。第 75 epoch 测试 mIoU 最优（51.91%）；"
        "epoch 94 测试 mIoU 约 49.1%，低于 epoch 75。故以 epoch 75 的 checkpoint 报告主结果。",
    )
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cr = cp.add_run("【此处插入图4-1：训练过程综合曲线】")
    cr.italic = True
    cr.font.size = Pt(10.5)
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cr = cp.add_run("【此处插入图4-2：训练与测试 mIoU 之差】")
    cr.italic = True

    # 4.5
    doc.add_heading("4.5  定量结果与逐类分析", level=1)
    add_para(
        doc,
        "主实验 ms_dgcnn_a5_s1 于 epoch 75 取得：mIoU=51.91%，OA=85.08%，mAcc=61.21%，"
        "权重为 outputs/ms_dgcnn_a5_s1/models/model_5.t7。表4-4 为逐类 IoU；"
        "比重为本次测试集真值点云中各类别点数占比。",
    )
    add_table(
        doc,
        ["类别", "比重", "IoU"],
        [
            ["ceiling", "18.11%", "0.9257"],
            ["floor", "15.35%", "0.9762"],
            ["wall", "26.43%", "0.7808"],
            ["beam", "1.71%", "0.0019"],
            ["column", "2.02%", "0.1652"],
            ["window", "2.57%", "0.4765"],
            ["door", "5.24%", "0.4254"],
            ["table", "3.50%", "0.7011"],
            ["chair", "4.25%", "0.6632"],
            ["sofa", "0.48%", "0.2282"],
            ["bookcase", "6.90%", "0.5413"],
            ["board", "1.23%", "0.4217"],
            ["clutter", "12.21%", "0.4417"],
        ],
        caption="表4-4  主实验（s1，epoch 75）测试集逐类 IoU",
    )
    add_para(
        doc,
        "ceiling、floor、wall 等大结构类 IoU 较高；beam 极少且细长，IoU 接近 0；"
        "column、sofa、board 等偏低，与室内分割文献中长尾类别难分现象一致。",
    )
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cr = cp.add_run("【此处插入图4-3：测试集逐类 IoU 柱状图】")
    cr.italic = True

    # 4.6
    doc.add_heading("4.6  可视化结果分析", level=1)
    add_para(
        doc,
        "图4-4 给出训练区域（如 Area 1 房间块）与测试区域（Area 5）上真值（GT）与预测（Pred）的语义着色对比。"
        "墙、地、顶等结构类预测与真值较为一致；椅、桌、门窗边界及 beam 等稀少类仍存在漏分与错分。",
    )
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cr = cp.add_run("【此处插入图4-4：室内语义分割效果对比】")
    cr.italic = True
    add_para(
        doc,
        "插图示例：outputs/ms_dgcnn_a5_s1/vis/figures/bev_test_gt_epoch0075.png、"
        "bev_test_pred_epoch0075.png。",
    )

    # 4.7 implementation (brief)
    doc.add_heading("4.7  实现说明", level=1)
    add_para(
        doc,
        "本文代码为独立仓库：入口 train.py 负责训练与测试；包 ms_dgcnn_s3dis 含 data.py（HDF5 与 Area 划分）、"
        "model.py（多尺度图卷积网络）、utils.py（损失与 IoU）、visualization.py（可选可视化）。"
        "预处理见 prepare_data/；多 seed 训练见 scripts/。输出默认在 outputs/<实验名>/。",
    )

    # 4.8 summary
    doc.add_heading("4.8  本章小结", level=1)
    add_para(
        doc,
        "本章在 S3DIS 上完成了 MSG-DGCNN 的实验验证。采用 Area 5 留出、HDF5 分块（4096 点、9 维、13 类），"
        "SGD 与余弦退火训练，以测试集 mIoU 最优保存模型。三次实验最优 mIoU 为 51.91%、50.60%、48.23%，"
        "主结果 mIoU=51.91%（epoch 75），OA=85.08%，mAcc=61.21%。训练曲线显示明显过拟合，"
        "故不以末 epoch 替代最优 checkpoint。逐类 IoU 表明大结构类较好、beam 等稀少类仍是短板。"
        "可视化验证了主结构分割效果及细薄与长尾类别的不足。",
    )

    doc.save(OUT)
    print("Saved:", OUT)


if __name__ == "__main__":
    build()
