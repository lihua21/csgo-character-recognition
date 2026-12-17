# -*- coding: utf-8 -*-
"""报告正文内容定义（由 build_report.py 渲染为 docx）。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "项目设计报告.docx"


def md_table(caption, headers, rows):
    lines = [caption, "", "| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines) + "\n"


ITEMS = []  # ("md", text) | ("img", filename, caption, width_cm) | ("code", text)


def md(text):
    ITEMS.append(("md", text.strip("\n") + "\n"))


def img(filename, caption, width_cm=15.0):
    ITEMS.append(("img", filename, caption, width_cm))


def code(text):
    ITEMS.append(("code", text.strip("\n")))


# --------------------------------------------------------------------------- 封面


def build_cover(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin, sec.right_margin = Cm(3.0), Cm(2.6)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(80)
    r = p.add_run("课程项目设计报告")
    r.font.size = Pt(18)
    r.font.east_asia_name = "黑体"
    r.font.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(40)
    r = p.add_run("CSGO 人物识别系统")
    r.font.size = Pt(30)
    r.font.east_asia_name = "黑体"
    r.font.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(14)
    r = p.add_run("基于 PyTorch 与 MobileNetV2 迁移学习的\nCT / T 阵营图像分类")
    r.font.size = Pt(14)
    r.font.east_asia_name = "宋体"

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(90)

    info = [("课程名称", "深度学习案例"), ("专业班级", "____________________"),
            ("学生姓名", "____________________"), ("学　　号", "____________________"),
            ("提交日期", "2026 年 12 月")]
    t = doc.add_table(rows=len(info), cols=2)
    t.alignment = 1  # center
    for attr in ("top", "bottom", "left", "right", "inside_h", "inside_v"):
        setattr(t.borders, attr, None)
    t.autofit = False
    t.columns[0].width = Cm(3.6)
    t.columns[1].width = Cm(7.4)
    for i, (k, v) in enumerate(info):
        t.rows[i].height = Cm(1.05)
        t.rows[i].height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
        for j, txt in enumerate((k, v)):
            cell = t.cell(i, j)
            cell.width = Cm(3.6) if j == 0 else Cm(7.4)
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER if j == 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = para.add_run(txt)
            run.font.size = Pt(14)
            run.font.east_asia_name = "宋体"


# --------------------------------------------------------------------------- 正文内容

md("""
# 文档说明与必含内容索引

本报告依据《深度学习案例项目要求》编写，完整呈现真实数据集证明、PyTorch 模型文件说明、TensorBoard 日志说明、训练曲线与运行说明五项必含内容。报告中的样本数量、训练指标、曲线与页面截图全部来自本项目在本机的真实运行结果，未做任何手工修改；报告结构参照课程提供的项目设计报告示例，正文共 14 节。

""" + md_table(
    "表 1  项目设计报告必含内容索引",
    ["必含内容", "本报告对应位置", "已形成的证据"],
    [
        ["真实数据集证明", "第 3 节", "来源与授权、2439 条划分清单、12 张样例图、清洗记录"],
        ["PyTorch 模型文件", "第 5 节", "models/best_model.pth、网络结构、参数量、加载与推理结果"],
        ["TensorBoard 日志", "第 6 节", "runs/ 目录结构、3 组实验、启动命令、日志截图"],
        ["Loss 与准确率曲线", "第 7 节", "TensorBoard 截图、曲线拐点与过拟合分析"],
        ["运行说明", "第 10 节", "环境安装、数据处理、训练、评估、TensorBoard 与前端命令"],
    ]) + """
相对课程演示版本的完善如下：

（1）原始数据按类别分层重新划分训练集、验证集与测试集，测试集不参与模型选择，解决原项目只有训练/验证两部分、无法给出独立测试结果的问题。

（2）增加 MD5 与 dHash 双重去重，降低 Roboflow 增强副本跨集合出现造成的数据泄漏风险。

（3）训练过程接入 TensorBoard，按 E1、E2、E3 三组实验分别记录训练/验证 Loss、训练/验证 Accuracy、验证集 Macro-F1 与学习率。

（4）模型结构、预处理与权重读写统一收拢到 src/model.py，修复原项目训练使用 192×192、Web 端使用 224×224 的预处理不一致问题。

（5）Web 端启动即加载 models/best_model.pth，新增 Top-3、推理耗时、模型版本、示例图片与异常输入处理，页面预测结果全部来自实时推理。
""")

# ---- 1 项目概述
md("""
# 1 项目概述

## 1.1 项目背景

CS:GO（Counter-Strike: Global Offensive）对局中，玩家分为反恐精英（CT）与恐怖分子（T）两个阵营，双方角色模型在服装颜色与装备轮廓上有明显差异。在游戏视频分析、精彩集锦自动剪辑、违规行为辅助审核等场景中，需要按截图自动判断画面中玩家所属阵营。人工逐帧判断效率低，且受画面缩放、遮挡和光照影响，结果不够稳定。本项目以游戏截图为输入，使用 PyTorch 构建图像分类模型，自动输出截图所属阵营（CT 或 T）及置信度，并通过网页前端展示实时推理结果。

项目范围限定为“单张截图、整图二分类、网页实时推理”。模型不负责检测人物位置，也不识别具体地图或武器；当截图不含人物、人物过小或被严重遮挡时，模型输出仅作为辅助参考，需要人工复核。这样的范围与课程学时匹配，也便于评阅教师现场上传图片验证模型是否真实参与预测。

## 1.2 建设目标

""" + md_table(
    "表 2  项目目标与验收成果",
    ["目标", "可验收成果"],
    [
        ["真实数据闭环", "6407 张公开游戏截图，经去重与分层划分形成 2439 张数据集，含划分清单与 12 张样例图"],
        ["模型训练与评估", "PyTorch 训练脚本、3 组实验权重、独立测试集指标、混淆矩阵与错误案例"],
        ["过程可视化", "runs/ 下 3 组 TensorBoard 日志，记录 Loss、Accuracy、Macro-F1 与学习率"],
        ["网页展示", "上传/拍照、格式与大小校验、实时调用模型，展示类别、置信度、Top-3 与耗时"],
        ["可复现交付", "完整源码、README、requirements.txt、Word 报告与演示视频"],
    ]) + """
## 1.3 用户场景

用户在浏览器中拖拽或选择一张游戏截图，前端先校验扩展名与文件大小并生成预览，再以 multipart/form-data 提交到后端 /predict 接口。后端将图片转换为 RGB、缩放到 224×224 并做 ImageNet 标准化，送入已加载的 MobileNetV2 模型，经 Softmax 得到两类概率，返回预测类别、中文类别、置信度、Top-3 列表、推理耗时与模型版本。页面据此渲染概率条，并在置信度低于 70% 时提示人工确认。整个过程不保存预测答案，结果完全由 models/best_model.pth 实时计算。
""")

# ---- 2 需求分析与系统设计
md("""
# 2 需求分析与系统设计

## 2.1 功能需求

""" + md_table(
    "表 3  前端与后端功能需求",
    ["编号", "功能", "验收要点"],
    [
        ["F1", "上传图片", "支持拖拽、点击选择与摄像头拍照，接受 JPG / PNG / BMP / WEBP"],
        ["F2", "输入校验", "前端检查扩展名与 8 MB 大小限制；后端校验扩展名、空文件、真实图片格式与最短边 32 像素"],
        ["F3", "实时推理", "调用 models/best_model.pth 返回 CT / T 两类概率"],
        ["F4", "结果展示", "显示预测类别、中文类别、置信度、Top-3 概率条、推理耗时与模型版本"],
        ["F5", "状态管理", "加载中、预测成功、预测失败三种状态明确区分"],
        ["F6", "二次操作", "提供“重新选择”与“再次预测”按钮"],
        ["F7", "服务监控", "提供 /health 与 /model-info 接口，页面显示模型状态与模型信息"],
        ["F8", "示例图片", "页面展示 12 张示例图，点击即可加载并发起预测"],
    ]) + """
## 2.2 系统总体设计
""")
img("fig_flow.png", "图 1  系统总体架构与离线训练、在线推理流程", 15.4)
md("""
系统分为离线训练与在线推理两条链路。离线阶段读取原始标注数据，经过去重、分层划分后进入 PyTorch 训练流程，训练指标写入 runs/ 下的 TensorBoard 日志，最佳权重保存为 models/best_model.pth；评估脚本在独立测试集上输出指标、混淆矩阵与错误案例。在线阶段由 Flask 在启动时加载该权重，前端只负责上传、校验与渲染结果，页面不保存任何预测答案。两条链路共用 src/model.py 中的模型结构与预处理定义，保证训练、评估、命令行推理与网页推理的输入分布一致。

## 2.3 非功能需求

可复现：训练固定随机种子 42，划分清单、超参数与权重配置随项目提交，任何一台安装依赖的机器都能复现三组实验。

一致性：训练、评估、predict.py 与 app.py 共用 build_model 与 build_transforms，避免尺寸、归一化参数不一致。

可用性：模型文件缺失时服务启动即失败并给出明确提示；单张推理异常返回 JSON 错误信息而不是 500 页面；页面在加载、成功、失败三种状态下都有明确反馈。

安全性：限制请求体 8 MB，校验文件真实格式，不将用户上传图片写入磁盘或用作训练数据。

性能：预热后 GPU 单图推理均值 6.58 ms，CPU 单图 19.6 ms，页面端到端约 17 ms，满足交互式使用要求。

## 2.4 技术选型

""" + md_table(
    "表 4  技术选型",
    ["环节", "技术", "说明"],
    [
        ["深度学习框架", "PyTorch 2.14.1 + torchvision 0.29.1", "训练、评估与推理统一使用"],
        ["模型", "MobileNetV2（ImageNet 预训练）", "轻量，可在普通显卡或 CPU 环境完成训练"],
        ["数据加载", "torchvision ImageFolder + DataLoader", "目录即标签，配合 transforms 完成预处理"],
        ["实验记录", "TensorBoard 2.22.0", "每个实验使用独立日志目录"],
        ["后端", "Flask 3.1.3", "提供前端页面与 JSON 接口"],
        ["前端", "原生 HTML + CSS + JavaScript", "无框架依赖，便于展示前后端调用过程"],
        ["评估与图表", "matplotlib + 自定义指标函数", "混淆矩阵、指标 JSON 与报告图表"],
    ]))

# ---- 3 真实数据集证明
md("""
# 3 真实数据集证明

## 3.1 数据来源与授权

本项目使用 Roboflow 公开的 CS:GO 玩家目标检测数据集（导出目录名 CSGO TRAIN YOLO V5，导出时间 2021-08-11）。原始数据共 6407 张 640×640 的游戏截图，采用 YOLO v5 标注格式，标注类别为 CT 与 T 两类玩家。数据集说明文件标注的许可为 Public Domain（公有领域），可用于课程学习与研究。

""" + md_table(
    "表 5  数据来源与授权说明",
    ["项目", "内容"],
    [
        ["数据集名称", "CS:GO 玩家目标检测数据集（CSGO TRAIN YOLO V5）"],
        ["来源平台", "Roboflow，导出时间 2021-08-11，说明文件见原始目录 README.dataset.txt"],
        ["原始规模", "6407 张 640×640 JPG 截图，YOLO v5 标注格式（train 5939 / valid 431 / test 37）"],
        ["标注类别", "0 = CT，1 = T"],
        ["许可", "Public Domain（公有领域），可自由使用"],
        ["使用范围", "仅用于课程学习与模型评估，不用于商业服务"],
        ["隐私说明", "数据为游戏画面，不含真实人脸、车牌等个人身份信息"],
    ]) + """
数据使用声明：原始标注只给出玩家框的位置与类别，本项目按“图中出现次数最多的类别”将其转换为整图标签；提交的样例图只保留图像内容，不携带 EXIF 定位与设备信息；项目不采集任何真实个人信息，也不将用户上传图片保存为训练数据。

## 3.2 数据规模与划分

原始数据 6407 张中，97 张因标签为空或无法解析被剔除，6310 张进入整理流程。由于 Roboflow 对每张原始截图做过 3 份增强（随机裁剪、旋转、错切），若直接随机划分，同一原图的不同增强副本会分别进入训练集与测试集，造成数据泄漏。为此，整理脚本 src/prepare_data.py 先按文件 MD5 去除完全重复图片（本次为 0 张），再计算 64 位 dHash 感知哈希，在同一类别内将汉明距离不超过 3 的图片视为同一原图的增强副本予以剔除，共剔除 3915 张，保留 2439 张独立图片。随后按类别分层、固定随机种子 42，以 70% / 15% / 15% 划分训练集、验证集与测试集。

""" + md_table(
    "表 6  数据规模与独立划分",
    ["类别", "训练集", "验证集", "测试集", "合计"],
    [["CT", 788, 169, 170, 1127], ["T", 918, 196, 198, 1312],
     ["合计", 1706, 365, 368, 2439]]) + """
训练集用于参数更新，验证集用于选择最佳 Epoch 与模型，测试集只在最终评估时使用一次。划分结果写入 dataset/dataset_manifest.csv，每条记录包含文件名、类别、类别编号、所属划分、原始划分、原始文件路径、MD5 与 dHash 共 8 个字段，评阅教师可据此核对每张图片的来源与归属，并复核不存在跨集合重复。
""")
img("fig_class_dist.png", "图 2  各类别样本数量与训练集、验证集、测试集比例", 15.0)
md("""
从图 2 可以看出，T 类样本（1312 张）比 CT 类（1127 张）多约 16.4%，两者差距不悬殊，因此训练时未做重采样，而是通过数据增强与 label smoothing 缓解类别不均衡带来的偏向；测试集中两类样本比例与整体一致（CT 170 张、T 198 张），指标采用 Macro 平均以平等对待两个类别。

## 3.3 数据样例与清洗记录
""")
img("fig_samples.png", "图 3  数据集样例图（上排 6 张为 CT，下排 6 张为 T）", 15.4)
md("""
图 3 中的 12 张样例图取自 dataset/samples 目录，文件命名为“类别_序号_原文件名”。可以看到 CT 角色服装偏蓝灰与深色、装备轮廓紧凑，T 角色服装偏黄褐与暗红；同时截图中人物大小差异很大，既有占据画面中心的中近景，也有只占画面很小比例的远景，背景以沙色墙面、木箱、街道为主。这些特点决定了模型既需要识别服装颜色，也需要借助人物轮廓，而不能只依赖背景。

""" + md_table(
    "表 7  数据清洗与质量检查记录",
    ["检查项", "处理方式", "结果"],
    [
        ["标签缺失", "标签文件为空或有效行不足 5 列的图片不计入", "剔除 97 张"],
        ["完全重复", "按文件 MD5 比对，重复者只保留一张", "0 张"],
        ["近似重复", "同一类别内 dHash 汉明距离 ≤ 3 视为增强副本并剔除", "剔除 3915 张，保留 2439 张"],
        ["跨集合泄漏", "划分后复核 MD5 与 dHash，确认无同一图片跨集合", "通过"],
        ["格式统一", "读取时统一转换为 RGB 并缩放为 224×224 张量", "全部样本可正常读取"],
        ["类别平衡", "T 类比 CT 多 16.4%，采用增强与 label smoothing 缓解", "测试集两类召回率接近（0.9941 / 0.9949）"],
    ]))

# ---- 4 数据探索与预处理
md("""
# 4 数据探索与预处理

## 4.1 数据特点与探索结论

数据集全部为第一人称或第三人称游戏截图，画面中除玩家外还有大量墙面、地面、木箱等背景，人物在画面中的占比从不足 5% 到超过 60% 不等。标注来自 Roboflow 的自动增强流程，数据中包含旋转、错切与裁切后的样本（图 8 中的第二个错误案例即为旋转后的画面）。经过去重后，训练集 1706 张、验证集 365 张、测试集 368 张，规模满足课程对二分类项目每类不少于 100 张的要求。

## 4.2 预处理流程

""" + md_table(
    "表 8  训练、验证与测试预处理",
    ["数据阶段", "处理步骤", "目的"],
    [
        ["训练集（E3）", "RandomResizedCrop(224, scale=0.7~1.0)", "模拟人物远近与构图变化"],
        ["训练集（E3）", "RandomHorizontalFlip(p=0.5)", "增加左右视角变化"],
        ["训练集（E3）", "RandomRotation(8)", "适应轻微倾斜的画面"],
        ["训练集（E3）", "ColorJitter(0.2, 0.2, 0.15, 0.03)", "降低光照与色调偏差"],
        ["训练集（E1 / E2）", "Resize(输入尺寸) + RandomHorizontalFlip(p=0.5)", "基线实验只保留最小增强"],
        ["全部阶段", "ToTensor + ImageNet 均值方差归一化", "与预训练权重的输入分布一致"],
        ["验证 / 测试 / 推理", "Resize((224, 224)) + ToTensor + Normalize", "保证评估与线上推理结果一致"],
    ]) + """
上述预处理统一定义在 src/model.py 的 build_transforms 中，训练脚本、评估脚本、命令行推理与 Flask 服务都调用同一函数。原项目中 train.py 与 predict.py 使用 192×192，而 app.py 使用 224×224，导致网页端与命令行结果存在偏差，本次重构已彻底修复该问题。

## 4.3 实验设计

""" + md_table(
    "表 9  三组对照实验设计",
    ["实验", "模型", "输入", "训练策略", "优化器与学习率", "数据增强", "实验目的"],
    [
        ["E1", "SimpleCNN（4 个卷积块）", "128×128", "从零训练，15 Epoch，batch 32", "Adam，1e-3，余弦退火", "仅水平翻转", "建立不使用预训练的基线"],
        ["E2", "MobileNetV2", "224×224", "冻结主干，仅训练 2,562 个分类头参数，10 Epoch，batch 32", "Adam，1e-3，余弦退火", "仅水平翻转", "验证 ImageNet 特征的可迁移性"],
        ["E3", "MobileNetV2", "224×224", "全量微调，15 Epoch，batch 48", "AdamW，3e-4，weight_decay 1e-4，余弦退火，label smoothing 0.05", "4 种增强", "选择最终模型"],
    ]) + """
三组实验使用完全相同的数据划分与测试集，日志、权重与配置分别保存，互不覆盖。E1 与 E2 的对比用于说明预训练特征的作用，E2 与 E3 的对比用于说明全量微调相对于只训练分类头的价值。最终提交的 models/best_model.pth 依据验证集准确率选择，而不是根据测试集反复调参。
""")

# ---- 5 模型文件说明
md("""
# 5 PyTorch 模型文件说明

## 5.1 最终模型配置

""" + md_table(
    "表 10  最终模型配置",
    ["项目", "配置"],
    [
        ["模型名称", "MobileNetV2（torchvision.models.mobilenet_v2）"],
        ["预训练权重", "MobileNet_V2_Weights.DEFAULT（ImageNet-1K）"],
        ["输入尺寸", "3×224×224，ImageNet 均值 [0.485, 0.456, 0.406]、方差 [0.229, 0.224, 0.225] 归一化"],
        ["输出类别", "2 类：CT（0）、T（1）"],
        ["分类头", "Dropout(0.3) + Linear(1280, 2)"],
        ["参数量", "2,226,434（约 2.23 M）；E3 全部可训练，E2 仅分类头 2,562 个参数可训练"],
        ["损失函数", "CrossEntropyLoss（label_smoothing=0.05）"],
        ["优化器", "AdamW，weight_decay=1e-4"],
        ["学习率策略", "初始 3e-4，CosineAnnealingLR，eta_min=3e-6"],
        ["批次大小 / 训练轮数", "48 / 15"],
        ["最佳权重", "models/best_model.pth（Epoch 13，验证准确率 99.18%）"],
    ]) + """
## 5.2 网络结构与选择依据
""")
img("fig_network.png", "图 4  MobileNetV2 网络结构示意图", 15.4)
md("""
MobileNetV2 以深度可分离卷积和倒残差结构为核心，在 224×224 输入下经过 1 次标准卷积、7 个阶段的倒残差块、1×1 卷积升维到 1280 通道，再经全局平均池化得到 1280 维特征，最后接 Dropout 与全连接层输出两类得分。选择该模型的原因有三点：一是参数量仅 2.23 M，在课程提供的 RTX 3060 Laptop 上 15 个 Epoch 只需约 7 分钟，普通 CPU 也能完成推理；二是 ImageNet 预训练权重包含丰富的纹理与轮廓特征，适合小规模游戏截图数据；三是模型结构清晰，便于在报告中说明并现场展示。按照课程要求，本项目只将预训练权重作为初始化，随后在本项目数据上完成了训练、验证、测试与权重保存。

## 5.3 关键结构代码

模型构建与分类头替换的代码如下（src/model.py 节选）：
""")
code("""def build_model(arch="mobilenet_v2", num_classes=2, pretrained=True, dropout=0.3):
    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(model.last_channel, num_classes),
        )
        return model
    if arch == "simple_cnn":
        return SimpleCNN(num_classes=num_classes, dropout=dropout)""")
md("""
## 5.4 模型文件清单、加载与推理

""" + md_table(
    "表 11  模型文件清单",
    ["文件", "用途", "提交要求"],
    [
        ["models/best_model.pth", "最终模型权重与配置字典", "必须存在，src/app.py 与 src/predict.py 可直接加载"],
        ["models/E1_baseline_cnn.pth 等", "三组实验各自的最佳权重", "用于复现实验对比"],
        ["src/model.py", "模型结构、预处理与 checkpoint 读写", "训练、评估、推理与服务共同导入"],
        ["runs/<实验>/history.json", "每个 Epoch 的训练与验证指标", "与 TensorBoard 日志一一对应"],
    ]) + """
checkpoint 以字典形式保存，包含 arch（模型结构）、class_names（类别顺序）、img_size（输入尺寸）、model_state_dict（权重）、best_val_acc、best_epoch 与完整的训练 config。加载时先按 arch 与类别数重建网络，再载入权重并切换到 eval 模式，因此部署时不需要在推理代码中重复硬编码模型结构。加载与推理代码如下：
""")
code("""device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, ckpt = load_model("models/best_model.pth", device=str(device))
transform = build_transforms(ckpt["img_size"], train=False)

img = Image.open(path).convert("RGB")
tensor = transform(img).unsqueeze(0).to(device)
with torch.no_grad():
    probs = torch.softmax(model(tensor), dim=1)[0].cpu()""")
md("""
提交前使用命令行推理脚本对一张样例图进行了加载与推理验证，输出如下：
""")
code("""> python src/predict.py --image dataset/samples/CT_01_csgo1628634575481606000_png_jpg.rf.85753ef2516b996961b49fb64e5cd8e7.jpg
模型: models/best_model.pth | arch=mobilenet_v2 | 输入 224x224 | 类别 ['CT', 'T']

图片: dataset/samples/CT_01_...jpg
预测类别: CT（反恐精英（CT））
置信度: 97.32%
推理耗时: 164.94 ms（cuda，含首次预热）
Top-K:
  Top-1: CT  97.32%
  Top-2: T  2.68%""")
md("""
上述结果与网页端对同一张图片的输出（CT，97.32%）完全一致，说明模型文件可被正确加载并参与实时推理。首次调用耗时较高是因为包含 CUDA 上下文与算子初始化，预热后的耗时见 9.2 节。
""")

# ---- 6 TensorBoard
md("""
# 6 TensorBoard 日志说明

## 6.1 日志目录结构

三组实验分别写入独立的日志目录，每个目录包含 TensorBoard 事件文件与训练脚本同步写出的 history.json：
""")
code("""runs/
├── E1_baseline_cnn/
│   ├── events.out.tfevents.1797508xxx
│   └── history.json
├── E2_mobilenet_frozen/
│   ├── events.out.tfevents.1797508xxx
│   └── history.json
└── E3_mobilenet_finetune/
    ├── events.out.tfevents.1797508xxx
    └── history.json""")
md("""
""" + md_table(
    "表 12  TensorBoard 日志与实验对应关系",
    ["日志目录", "对应实验", "关键超参数", "记录内容"],
    [
        ["E1_baseline_cnn", "E1 轻量 CNN 基线", "128×128，15 Epoch，Adam 1e-3，无预训练，无增强", "Loss、Accuracy、Macro-F1、LearningRate"],
        ["E2_mobilenet_frozen", "E2 冻结主干", "224×224，10 Epoch，Adam 1e-3，冻结 features", "同上"],
        ["E3_mobilenet_finetune", "E3 全量微调", "224×224，15 Epoch，AdamW 3e-4，增强 + label smoothing", "同上"],
    ]) + """
## 6.2 记录代码与启动方式

训练脚本在每个 Epoch 结束时把指标写入 TensorBoard，标签与课程要求一致：
""")
code("""writer = SummaryWriter(log_dir="runs/E3_mobilenet_finetune")
writer.add_scalar("Loss/train", train_loss, epoch)
writer.add_scalar("Loss/val", val_loss, epoch)
writer.add_scalar("Accuracy/train", train_acc, epoch)
writer.add_scalar("Accuracy/val", val_acc, epoch)
writer.add_scalar("F1/val_macro", val_f1, epoch)
writer.add_scalar("LearningRate", current_lr, epoch)
writer.flush()""")
md("""
在项目根目录执行以下命令启动 TensorBoard，浏览器访问 http://localhost:6006，在左侧勾选三组实验即可在同一坐标系下对比：
""")
code("""tensorboard --logdir runs --port 6006""")
md("""
## 6.3 TensorBoard 截图
""")
img("fig_tensorboard_loss.png", "图 5  TensorBoard 中三组实验的 Loss/train 与 Loss/val 曲线截图", 15.4)
md("""
图 5 为真实启动 TensorBoard 后截取的 SCALARS 页面。左侧 Runs 列表中 E1_baseline_cnn、E2_mobilenet_frozen、E3_mobilenet_finetune 三组实验全部被选中。Loss/train 卡片中，E1（深蓝）与 E2（青色）的训练 Loss 从约 0.62–0.66 缓慢下降到 0.28–0.39，E3（粉色）从 0.50 快速下降到 0.13；Loss/val 卡片中 E3 在第 1 个 Epoch 即降至 0.30，随后稳定在 0.14 附近，而 E1、E2 的验证 Loss 长期在 0.4 上下波动。曲线形态与第 7 节的逐轮分析一致。
""")

# ---- 7 训练配置与结果
md("""
# 7 训练配置与实验结果分析

## 7.1 实验环境与训练配置

""" + md_table(
    "表 13  实验环境",
    ["组件", "版本 / 型号", "说明"],
    [
        ["操作系统", "Windows 11", "本机训练与测试环境"],
        ["Python", "3.13", "使用独立虚拟环境安装依赖"],
        ["PyTorch / torchvision", "2.14.1+cu126 / 0.29.1+cu126", "CUDA 12.6 版本"],
        ["GPU", "NVIDIA GeForce RTX 3060 Laptop GPU（6 GB）", "CUDA 可用时自动使用，否则回退 CPU"],
        ["Flask / TensorBoard", "3.1.3 / 2.22.0", "网页服务与日志可视化"],
        ["随机种子", "42", "random、numpy、torch 与 CUDA 全部固定"],
    ]) + """
训练脚本在每轮结束后打印并记录训练 Loss、训练 Accuracy、验证 Loss、验证 Accuracy、验证集 Macro-F1 与当前学习率；验证准确率创新高时保存当前权重，训练结束后再恢复为最佳轮次的权重并写入 models/ 目录。E3 的完整超参数见 5.1 节表 10，三组实验的差异见 4.3 节表 9。训练在单卡 GPU 上完成，E1、E2、E3 的用时分别为 225.1 s、184.8 s 与 430.9 s。

## 7.2 Loss 与 Accuracy 曲线分析
""")
img("fig_curves.png", "图 6  三组实验的 Loss、Accuracy、学习率与验证集 Macro-F1 曲线", 15.4)
md("""
图 6 由 runs/ 中的 TensorBoard 事件数据直接绘制，实线为训练集、虚线为验证集。结合曲线可以得出以下结论：

（1）E1 轻量 CNN 基线：训练 Loss 从 0.664 降至 0.283，训练准确率从 62.4% 升至 88.3%，但验证准确率在 58.6%–83.6% 之间反复波动，第 15 轮才达到最佳 83.56%，验证 Loss 从 0.657 降到 0.359。训练集与验证集准确率相差约 5 个百分点，且验证曲线抖动明显，说明 38.9 万参数从零训练、仅有 1706 张训练图片时方差较大，泛化能力有限。

（2）E2 冻结主干：可训练参数只有分类头的 2562 个，训练 Loss 从 0.619 降至 0.386，验证准确率在第 1 轮为 69.9%，第 6 轮达到最佳 84.93% 后连续 4 轮不再提升，验证 Loss 稳定在 0.40 附近。此时训练准确率也只有 84.5%，属于典型的欠拟合：ImageNet 特征能够区分大部分样本，但冻结的特征对游戏角色服装的针对性不足，模型容量被限制在分类头。

（3）E3 全量微调：第 1 轮验证准确率即达到 92.6%，第 3 轮达到 98.4%，第 13 轮达到最佳 99.18%，第 15 轮回落到 98.9%。训练 Loss 从 0.495 降到 0.126，训练准确率在第 13 轮达到 100%，验证 Loss 稳定在 0.143 附近，训练与验证准确率差距约 0.8 个百分点。后 3 轮验证指标不再提升而训练准确率已饱和，属于轻微过拟合，因此最终权重选择第 13 轮而不是最后一轮。

（4）学习率曲线：三组实验均使用余弦退火。E1、E2 从 1e-3 衰减到 2e-5 左右，E3 从 3e-4 衰减到 6.25e-6，与各自的训练轮数对应。E3 学习率较小且配合 label smoothing，使后期验证 Loss 曲线比 E1、E2 平稳得多。

（5）横向对比：E1 到 E2 引入预训练特征后验证准确率提升 1.4 个百分点，E2 到 E3 解冻全部参数并加入增强后提升 14.3 个百分点，说明对于游戏截图这类与 ImageNet 分布差异较大的数据，仅使用预训练特征还不够，需要在目标任务上完成特征微调。

## 7.3 测试集结果

""" + md_table(
    "表 14  三组实验测试集结果对比",
    ["实验", "最佳验证准确率", "测试集准确率", "Macro-F1", "参数量（可训练）", "训练用时"],
    [
        ["E1", "83.56%（Epoch 15）", "86.14%（317/368）", "0.8609", "389,410", "225.1 s"],
        ["E2", "84.93%（Epoch 6）", "86.96%（320/368）", "0.8692", "2,226,434（2,562）", "184.8 s"],
        ["E3", "99.18%（Epoch 13）", "99.46%（366/368）", "0.9945", "2,226,434", "430.9 s"],
    ]) + """
三组实验的测试集准确率与验证准确率趋势一致，E1、E2 的测试结果略高于验证结果，说明验证集划分没有偏难，模型选择过程也没有用到测试集信息。E3 相比 E2 在测试集上提升 12.5 个百分点。

""" + md_table(
    "表 15  最佳模型（best_model.pth）测试集指标",
    ["指标", "数值", "说明"],
    [
        ["Top-1 Accuracy", "99.46%", "366 / 368 张测试图片预测正确"],
        ["Macro Precision", "0.9945", "两类精确率的算术平均"],
        ["Macro Recall", "0.9945", "两类召回率的算术平均"],
        ["Macro F1", "0.9945", "综合 Precision 与 Recall"],
        ["CT Precision / Recall / F1", "0.9941 / 0.9941 / 0.9941", "支持数 170"],
        ["T Precision / Recall / F1", "0.9949 / 0.9949 / 0.9949", "支持数 198"],
        ["CPU 单图耗时", "19.6 ms", "均值，batch=1，预热后统计"],
        ["GPU 单图耗时", "6.58 ms", "RTX 3060 Laptop，均值，batch=1，预热后统计"],
    ]) + """
需要说明的是，99.46% 的测试准确率明显高于课程示例中的 91.5%，为排除数据泄漏导致的虚高，本项目额外做了两项检查：一是划分后复核 MD5 与 dHash，确认不存在完全重复或近似重复的图片跨集合；二是对测试集与训练集图片计算 32×32 灰度余弦相似度，只有 4.6% 的测试图片与某张训练图片的相似度达到 0.95 以上，剔除这些图片后剩余 323 张（相似度均低于 0.90）的准确率仍为 99.38%。这说明高准确率主要来自任务本身类别差异明显（两个阵营的角色模型颜色与轮廓区别清晰）以及预训练特征的有效性。另一方面，数据集场景与分辨率较为单一，该指标应理解为当前数据分布下的上限参考，换成不同地图、不同分辨率或真实对局截图时准确率会有所下降。

## 7.4 混淆矩阵与错误案例
""")
img("fig_confusion.png", "图 7  最佳模型在测试集上的混淆矩阵", 9.2)
md("""
图 7 的混淆矩阵（行为真实类别、列为预测类别）显示：170 张 CT 中有 169 张预测正确、1 张误判为 T；198 张 T 中有 197 张预测正确、1 张误判为 CT。两类错误各 1 例，模型没有明显偏向某一类别。

""" + md_table(
    "表 16  典型错误案例与原因分析",
    ["样本文件名（省略前缀）", "真实", "预测", "置信度", "可能原因", "改进方向"],
    [
        ["csgo1628635695477662400", "CT", "T", "62.65%", "人物在画面中很小（约 40 像素高），周围为暖色沙地与土墙，人物受击光效偏黄，与 T 的黄褐色外观接近", "补充小目标与暖光样本；先检测人物再裁剪分类"],
        ["csgo1628634399230631800", "T", "CT", "50.17%", "画面为旋转后的木门场景，T 角色仅在底部露出头部与枪械，主体被裁切，模型主要依据门板背景判断，两类概率接近（CT 50.17% / T 49.83%）", "过滤旋转与严重裁切的样本；加入多尺度输入与上下文裁剪"],
    ]))
img("fig_cases.png", "图 8  测试集正确预测案例（左 5 张）与错误预测案例（右 2 张）", 15.4)
md("""
图 8 左侧 5 个正确案例的置信度为 94.65%–98.38%，画面中 CT 角色均为中近景，蓝灰色服装与装备轮廓清晰，说明模型在人物完整、光照正常时判断稳定。右侧 2 个错误案例的置信度分别为 62.65% 与 50.17%，明显低于正确案例：第一个案例人物过小且处于暖色光效中，第二个案例人物几乎完全被裁切出画面。由此可以得到两点启示：一是置信度可以作为人工复核的参考，前端已对低于 70% 的结果给出“建议人工确认”的提示；二是整图分类对人物过小或被遮挡的截图存在固有局限，后续应引入人物检测或多尺度输入。
""")

# ---- 8 前端
md("""
# 8 前端页面与接口设计

## 8.1 页面功能

前端由 frontend/index.html、style.css、script.js 三个文件组成，页面采用“顶部状态 + 左右双栏 + 底部信息”的布局：左栏为上传与预览区，右栏为预测结果区，底部依次为模型介绍、数据说明与示例图片。

""" + md_table(
    "表 17  前端页面区域与功能",
    ["区域", "显示内容", "交互要求"],
    [
        ["顶部状态", "项目名称、模型版本与加载状态", "模型加载失败时状态点变红并给出提示"],
        ["上传与预览区", "拖拽区、图片预览、文件名与大小", "支持选择、拖拽与摄像头拍照；校验格式与 8 MB 大小；“重新选择”清空"],
        ["预测结果区", "预测类别、中文类别、置信度、Top-3、耗时、模型版本、图片尺寸", "加载中 / 成功 / 失败三种状态；“再次预测”重新调用接口"],
        ["模型介绍", "模型结构、输入尺寸、类别、验证准确率、参数量、推理设备", "从 /model-info 接口实时获取"],
        ["数据说明", "数据来源、去重与划分说明", "静态说明文字"],
        ["示例图片", "12 张样例缩略图", "点击后自动加载图片并发起预测"],
    ]))
img("fig_frontend.png", "图 9  前端页面运行效果（上传 CT 样例图，模型实时返回 CT 97.32%）", 14.6)
md("""
图 9 为系统真实运行时的页面截图：顶部显示模型已加载（mobilenet_v2-e13）；左栏显示已上传图片的预览、文件名、大小以及“重新选择”“再次预测”按钮；右栏显示预测类别 CT、中文类别“反恐精英（CT）”、置信度 97.32%、Top-3 概率条、推理耗时 16.75 ms、模型版本与图片尺寸；底部模型介绍与示例图片均由后端接口提供。页面中的类别与概率全部来自 /predict 返回的 JSON，JavaScript 中没有写死任何预测结果。
""")
md("""
## 8.2 接口设计

""" + md_table(
    "表 18  前后端接口",
    ["方法", "路径", "功能", "返回"],
    [
        ["GET", "/", "打开前端页面", "HTML"],
        ["POST", "/predict", "上传图片并推理", "JSON"],
        ["GET", "/health", "检查服务与模型状态", "JSON 与状态码"],
        ["GET", "/model-info", "返回模型名称、版本、类别、输入尺寸、参数量", "JSON"],
        ["GET", "/api/samples", "返回示例图片列表", "JSON"],
        ["GET", "/samples/<name>", "读取示例图片文件", "图片"],
    ]) + """
/predict 接口对同一张 CT 样例图的真实返回如下（字段已省略 probabilities 中的冗余项）：
""")
code("""{
  "success": true,
  "prediction": "CT",
  "category": "反恐精英（CT）",
  "confidence": 97.32,
  "top3": [
    {"class": "CT", "class_zh": "反恐精英（CT）", "score": 0.9732},
    {"class": "T",  "class_zh": "恐怖分子（T）",  "score": 0.0268}
  ],
  "latency_ms": 16.75,
  "image_size": [640, 640],
  "model_version": "mobilenet_v2-e13",
  "model_name": "mobilenet_v2"
}""")
md("""
后端处理顺序为：检查模型是否已加载 → 检查 image 字段是否存在 → 检查扩展名是否在白名单 → 检查文件是否为空与是否超过 8 MB → 使用 Pillow 的 verify 校验真实图片格式 → 检查最短边是否小于 32 像素 → 预处理并推理。模型在服务启动时加载一次并常驻内存，推理阶段使用 model.eval() 与 torch.no_grad()；请求体上限由 Flask 的 MAX_CONTENT_LENGTH 控制，超限时返回 413 与 JSON 错误信息。二分类任务只有两个类别，Top-3 实际返回全部两个类别，页面在 Top-3 列表下方给出了说明。
""")

# ---- 9 系统测试
md("""
# 9 系统测试

## 9.1 功能与异常测试

系统测试脚本 src/system_test.py 会自动启动 Flask 服务，依次发送正常与异常请求，并核对返回的状态码与 JSON 内容。11 项测试全部通过，结果见表 19。

""" + md_table(
    "表 19  功能与异常测试结果",
    ["编号", "测试输入", "预期结果", "实测结果"],
    [
        ["T01", "GET /health", "HTTP 200，model_loaded=true", "通过，返回 status=ok"],
        ["T02", "GET /model-info", "返回模型名称、输入尺寸与类别", "通过，arch=mobilenet_v2，input=224，classes=[CT, T]"],
        ["T03", "正常 JPG（CT 样例）", "返回类别、置信度、Top-3 与耗时", "通过，CT 97.32%，耗时 197.06 ms（首次调用含预热）"],
        ["T04", "正常 JPG（T 样例）", "返回类别与置信度", "通过，T 99.11%"],
        ["T05", "上传 note.txt", "HTTP 400，提示格式不支持", "通过，返回“不支持的图片格式 .txt”"],
        ["T06", "文本改名为 fake.jpg", "HTTP 400，提示无法解析图片", "通过，返回“无法解析图片”"],
        ["T07", "空文件 empty.jpg", "HTTP 400，提示文件为空", "通过，返回“文件为空”"],
        ["T08", "9 MB 图片", "HTTP 413，提示文件过大", "通过，返回“单个图片不能超过 8 MB”"],
        ["T09", "16×16 图片", "HTTP 400，提示尺寸过小", "通过，返回“最短边需不小于 32 像素”"],
        ["T10", "POST /predict 缺少 image 字段", "HTTP 400，提示缺少字段", "通过，返回“请求中缺少图片字段 image”"],
        ["T11", "GET /api/samples", "返回不少于 10 张示例图", "通过，返回 12 张"],
    ]) + """
除接口测试外，还在 Chrome 浏览器中完成了页面操作测试：点击选择图片、拖拽上传、示例图片点击预测、重新选择、再次预测以及伪造图片的错误提示均正常工作；页面在 1280×900 与 1920×1080 分辨率下布局完整。

## 9.2 性能测试

性能测试由 src/evaluate.py 完成：模型预热 3 次后，对同一输入连续前向 20 次、每次重复 3 遍，统计单张图片推理耗时（不含网络传输与磁盘读取）。

""" + md_table(
    "表 20  推理性能测试",
    ["测试环境", "单图耗时均值", "单图耗时中位数", "说明"],
    [
        ["GPU（RTX 3060 Laptop，CUDA）", "6.58 ms", "6.39 ms", "batch=1，预热后统计"],
        ["CPU", "19.60 ms", "19.67 ms", "batch=1，预热后统计"],
        ["Web 端到端（GPU）", "16.75 ms", "—", "含图片解码、预处理、推理与 JSON 返回，取自图 9 页面显示值"],
    ]) + """
GPU 单图推理在 10 ms 以内，CPU 也能在 20 ms 左右完成，满足网页交互需求。首次请求因为需要初始化 CUDA 上下文，耗时约 160–200 ms，随后恢复到 10–20 ms，这属于正常现象，已在 README 的已知问题中说明。
""")

# ---- 10 运行说明
md("""
# 10 运行说明

## 10.1 环境要求

本项目在 Windows 11 + Python 3.13 + PyTorch 2.14.1（CUDA 12.6）+ torchvision 0.29.1 环境下开发与测试，另需 Flask 3.1.3、TensorBoard 2.22.0、Pillow 13.0、NumPy 2.5.5、matplotlib 3.10 与 scikit-learn 1.8，完整版本见表 13。无 NVIDIA 显卡时可安装 PyTorch 的 CPU 版本，训练速度会明显变慢，但不影响代码运行与网页推理。所有依赖均列在 requirements.txt 中，安装命令见 10.2 节。

## 10.2 从安装环境到前端启动的完整命令

以下命令均在项目根目录（CSGO人物识别系统/）执行：
""")
code("""# 1. 创建并激活虚拟环境
python -m venv .venv
.venv\\Scripts\\activate

# 2. 安装依赖（PyTorch 可换用 CPU 版本）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 3. 整理数据集（可选，压缩包已包含 dataset/ 划分结果）
python src/prepare_data.py --raw-dir "../CSGO TRAIN YOLO V5" --out-dir dataset

# 4. 训练三组实验（E3 训练结束会另存 models/best_model.pth）
python src/train.py --run-name E1_baseline_cnn --arch simple_cnn --img-size 128 --epochs 15 --batch-size 32 --lr 1e-3 --optimizer adam --weight-decay 0 --scheduler cosine --aug 0
python src/train.py --run-name E2_mobilenet_frozen --arch mobilenet_v2 --img-size 224 --epochs 10 --batch-size 32 --lr 1e-3 --optimizer adam --weight-decay 0 --scheduler cosine --aug 0 --freeze-backbone
python src/train.py --run-name E3_mobilenet_finetune --arch mobilenet_v2 --img-size 224 --epochs 15 --batch-size 48 --lr 3e-4 --optimizer adamw --weight-decay 1e-4 --label-smoothing 0.05 --aug 1 --scheduler cosine --save-best

# 5. 启动 TensorBoard 查看训练曲线
tensorboard --logdir runs --port 6006

# 6. 在独立测试集上评估
python src/evaluate.py --checkpoint models/best_model.pth --split test --out-dir results

# 7. 单张图片推理
python src/predict.py --image dataset/samples/CT_01_xxx.jpg

# 8. 启动后端与前端页面
python src/app.py
# 浏览器访问 http://127.0.0.1:5000""")
md("""
数据集目录结构为 dataset/train、dataset/val、dataset/test，每个目录下按 CT、T 两个类别子目录存放图片，划分清单为 dataset/dataset_manifest.csv。best_model.pth 的加载路径在 src/app.py 中固定为“项目根目录/models/best_model.pth”，在 src/predict.py 中默认为“models/best_model.pth”，可通过 --checkpoint 参数指定其他权重。README.md 中提供了与本报告一致的命令说明。

## 10.3 常见启动错误与解决方法

""" + md_table(
    "表 21  常见运行问题与解决方法",
    ["现象", "可能原因", "处理方法"],
    [
        ["启动报 FileNotFoundError: best_model.pth", "尚未训练或模型文件缺失", "先执行 E3 训练命令，或确认 models/ 目录下存在 best_model.pth"],
        ["页面顶部显示模型加载失败", "后端未启动或模型缺失", "查看终端日志与 http://127.0.0.1:5000/health 返回"],
        ["上传后提示“无法解析图片”", "文件不是真实图片或已损坏", "重新截图或转换为 JPG / PNG 后上传"],
        ["提示“文件过大”", "单张图片超过 8 MB", "压缩或裁剪后上传"],
        ["TensorBoard 没有曲线", "--logdir 路径不正确", "在项目根目录执行 tensorboard --logdir runs"],
        ["训练报类别顺序不一致", "数据目录不是 CT / T 结构", "重新执行 src/prepare_data.py 生成 dataset/"],
        ["Windows 下训练长时间无输出", "DataLoader 多进程阻塞", "脚本在 Windows 下默认 num_workers=0，无需额外设置"],
        ["首次预测耗时约 200 ms", "CUDA 上下文与算子预热", "属正常现象，后续请求约 10–20 ms"],
    ]))

# ---- 11 问题与改进
md("""
# 11 问题与改进

## 11.1 开发中遇到的问题与解决

（1）训练与推理预处理不一致。原项目 train.py、predict.py 使用 192×192 输入，而 app.py 使用 224×224，导致网页端结果与命令行推理不一致。解决方法是新增 src/model.py，统一模型构建、预处理与 checkpoint 读写，四个入口共同导入。

（2）数据划分缺少独立测试集且存在增强副本。原 prepare_data.py 只划分 train 与 val，且 Roboflow 对每张原图生成 3 份增强，随机划分会让副本跨集合。解决方法是重写 prepare_data.py，按标签多数类提取整图标签，使用 MD5 与 dHash 去重，再按类别分层划分 70% / 15% / 15%，并输出可核查的划分清单。

（3）Windows 下 DataLoader 多进程阻塞。num_workers 大于 0 时训练进程长时间无输出，改为 Windows 默认 num_workers=0 后训练正常，E3 的 15 个 Epoch 用时 430.9 s。

（4）前端结果区状态元素残留。加载中、空状态与结果内容同时显示，原因是 .result-loading 等元素的 display:flex 覆盖了 hidden 属性。在样式中加入 [hidden] { display: none !important; } 后恢复正常。

（5）模型结构与类别信息分散。原项目只有一个 csgo_classifier_best.pth，类别名、输入尺寸与模型结构分别硬编码在训练、预测与 Web 代码中。重构后 checkpoint 保存 arch、class_names、img_size 与 config，加载时自动重建模型，避免结构不一致。

（6）对异常高准确率的排查。E3 验证准确率接近 99% 时怀疑存在数据泄漏，通过划分后 MD5/dHash 复核、测试集与训练集余弦相似度检查以及剔除高相似样本复测（99.38%），确认结果真实，并在报告中如实说明了数据分布对指标的影响。

## 11.2 不足与后续改进

数据层面，数据集地图、分辨率与画风较为单一，后续可补充不同地图与真实对局录像截图，并构建场景不重叠的测试集。任务层面，整图二分类无法处理画面中同时出现多名不同阵营玩家的情况，可引入轻量目标检测模型先定位人物再分类。模型层面，可尝试 320×320 或 384×384 输入、CutMix 等增强，并对低置信度样本做温度校准。工程层面，生产部署可将 Flask 开发服务器换为 waitress 或 gunicorn，并增加请求日志与置信度阈值配置。
""")

# ---- 12 安全伦理
md("""
# 12 安全、伦理与学术规范

本项目使用的数据为公开游戏截图，不含真实人脸、车牌、住址等个人信息，仅用于课程学习与模型评估，符合数据集 Public Domain 许可。服务端对上传图片只在内存中处理，不写入磁盘，也不记录原始文件名；请求体限制为 8 MB，并校验扩展名、真实图片格式与最小尺寸，防止损坏或伪造文件导致服务异常。模型输出仅作为游戏内容分析的辅助手段，置信度低于 70% 时页面提示人工确认。项目参考了 PyTorch、torchvision、TensorBoard、Flask 官方文档与课程示例，均在参考文献中列出。

AI 工具使用说明：本项目在代码重构、报告文字整理与排版过程中使用了 AI 编程助手辅助生成和修改，所有代码均在本地真实运行验证，训练日志、指标、曲线与页面截图均由本人环境实际产生，作者能够解释并复现提交的全部内容。
""")

# ---- 13 结论
md("""
# 13 结论

本项目围绕 CS:GO 游戏截图的 CT / T 阵营识别，完成了从公开数据整理、去重与分层划分，到 PyTorch 迁移学习训练、TensorBoard 过程记录、独立测试集评估，再到 Flask 网页实时推理的完整闭环。三组对照实验表明：从零训练的轻量 CNN 测试准确率为 86.14%，冻结主干的 MobileNetV2 为 86.96%，全量微调后提升到 99.46%，验证了预训练特征与微调策略对该任务的有效性。系统在正常图片、格式错误、伪造扩展名、空文件、超大文件、尺寸过小、缺少字段等 11 项测试中全部通过，GPU 单图推理均值 6.58 ms，页面端到端约 17 ms。

项目的核心证据是相互对应的数据划分清单、模型权重、TensorBoard 日志、训练曲线、测试指标与可运行页面。后续可从场景不重叠测试集、人物检测处理多人与小目标、低置信度样本校准三个方向继续改进。
""")

# ---- 14 参考资料
md("""
# 14 参考资料与提交清单

""" + md_table(
    "表 22  参考资料",
    ["资料", "链接或说明"],
    [
        ["CS:GO 玩家检测数据集说明文件", "CSGO TRAIN YOLO V5/README.dataset.txt，Roboflow 导出，Public Domain，2021-08-11"],
        ["Roboflow 数据集平台", "https://public.roboflow.com/"],
        ["PyTorch 官方文档", "https://pytorch.org/docs/stable/"],
        ["torchvision 模型与预训练权重", "https://pytorch.org/vision/stable/models.html"],
        ["TensorBoard 文档", "https://www.tensorflow.org/tensorboard"],
        ["Flask 官方文档", "https://flask.palletsprojects.com/"],
        ["本项目源码仓库", "https://github.com/<your-account>/csgo-character-recognition（提交前替换为真实地址）"],
    ]) + """
""" + md_table(
    "表 23  最终提交自查表",
    ["提交项", "本项目对应材料", "提交前确认"],
    [
        ["Word 报告", "report/项目设计报告.docx", "补充封面姓名、班级、学号"],
        ["源代码链接", "source_repository.txt、README.md", "推送至开源平台并保留提交历史，链接可访问"],
        ["best_model.pth", "models/best_model.pth", "能被 src/app.py 与 src/predict.py 加载"],
        ["runs/ 日志与曲线", "runs/ 下三个实验目录、第 6、7 节截图", "TensorBoard 能读取并显示曲线，与实验一一对应"],
        ["前端截图", "第 8 节图 9", "当前为真实运行截图，可按需重新截取"],
        ["运行说明", "第 10 节与 README.md", "命令、路径、端口与提交代码一致"],
        ["演示视频", "video/演示视频链接.txt", "现场展示 TensorBoard 与前端推理"],
    ]))
