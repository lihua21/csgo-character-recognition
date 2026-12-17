<<<<<<< HEAD
深度学习大作业
=======
# CSGO 人物识别系统（CT / T 阵营图像分类）

基于 PyTorch、MobileNetV2 迁移学习与 Flask 的 CS:GO 游戏截图人物阵营识别系统。用户在前端上传游戏截图，后端加载 `models/best_model.pth` 实时推理，返回预测阵营（CT / T）、置信度、Top-3 结果与推理耗时。

- 课程：深度学习案例
- 任务类型：图像二分类（CT 反恐精英 / T 恐怖分子）
- 最终模型：`models/best_model.pth`（MobileNetV2 全量微调，输入 224×224，参数量 2.23 M）
- 测试集准确率：**99.46%**（366 / 368），Macro-F1 0.9945

## 1. 源码仓库链接

- 平台：GitHub / Gitee / GitLab（见 `source_repository.txt`）
- 项目地址：`[https://github.com/lihua21/csgo-character-recognition](https://github.com/lihua21/csgo-character-recognition/tree/master)`
- 仓库可见性：公开（或已向评阅教师授权访问）

## 2. 项目目录结构

```
CSGO人物识别系统/
├─ README.md                    本文件
├─ requirements.txt             Python 依赖
├─ source_repository.txt        开源平台源码链接
├─ src/
│  ├─ model.py                  模型结构、预处理、checkpoint 读写（训练/评估/推理/服务共用）
│  ├─ prepare_data.py           原始 YOLO 标注 → 去重 → 分层划分 → 划分清单
│  ├─ train.py                  训练脚本（TensorBoard、固定随机种子、多实验配置）
│  ├─ evaluate.py               测试集评估（指标、混淆矩阵、耗时基准）
│  ├─ predict.py                单张图片 / 批量目录推理
│  ├─ app.py                    Flask 后端（/predict、/health、/model-info）
│  ├─ visualize.py              生成报告图表（基于真实日志与数据）
│  └─ system_test.py            接口与前端自动化测试（可选）
├─ frontend/
│  ├─ index.html                页面结构
│  ├─ style.css                 页面样式
│  └─ script.js                 上传校验、摄像头拍照、调用 /predict、结果渲染
├─ dataset/
│  ├─ dataset_manifest.csv      2439 条样本清单（文件名、类别、划分、来源、MD5、dHash）
│  └─ samples/                  12 张样例图（CT 6 张、T 6 张）
├─ runs/                        TensorBoard 日志（E1 / E2 / E3 三组实验）
├─ models/
│  ├─ best_model.pth            最终最佳权重（E3，Epoch 13）
│  ├─ E1_baseline_cnn.pth       E1 权重
│  ├─ E2_mobilenet_frozen.pth   E2 权重
│  └─ E3_mobilenet_finetune.pth E3 权重
├─ results/                     评估结果（metrics.json、混淆矩阵、测试记录）
├─ report/
│  ├─ 项目设计报告.docx          项目设计报告（Word）
│  └─ figures/                  报告图表
└─ video/
   └─ 演示视频链接.txt            演示视频 / 网盘链接说明
```

## 3. 环境要求

| 组件 | 实测版本 | 说明 |
| --- | --- | --- |
| Python | 3.13 | 建议独立虚拟环境 |
| PyTorch | 2.14.1+cu126 | CPU 或与驱动匹配的 CUDA 版本 |
| torchvision | 0.29.1+cu126 | 与 PyTorch 配套 |
| Flask | 3.1.3 | 网页与 REST API |
| TensorBoard | 2.22.0 | 读取 runs/ 日志 |
| Pillow / NumPy | 13.0 / 2.5.5 | 图像读取与数值计算 |
| matplotlib / scikit-learn | 3.10 / 1.8 | 评估图表与指标 |
| 显卡（可选） | NVIDIA RTX 3060 Laptop 6 GB | 无 GPU 时自动使用 CPU |

## 4. 安装依赖

```bash
# 建议创建虚拟环境（Windows PowerShell / CMD）
python -m venv .venv
.venv\Scripts\activate

# 安装 PyTorch（CPU 版可去掉 --index-url）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 安装其余依赖
pip install -r requirements.txt
```

## 5. 数据集获取与整理

原始数据为 Roboflow 公开的 CS:GO 玩家目标检测数据集（YOLO 格式，6408 张 640×640 截图，标注 CT / T 两类玩家，Public Domain 许可）。因体量较大，压缩包内只保留划分清单与 12 张样例图，原始数据目录为 `CSGO TRAIN YOLO V5/`。

```bash
# 重新生成 dataset/train|val|test 与 dataset_manifest.csv（可选，仓库已包含整理结果）
python src/prepare_data.py --raw-dir "../CSGO TRAIN YOLO V5" --out-dir dataset
```

整理规则：按 YOLO 标签中多数类作为整图类别（0=CT，1=T）→ MD5 精确去重 → dHash 感知哈希去除近似重复（Roboflow 对每张原图做过 3 份增强）→ 按类别分层、固定随机种子 42 划分为 70% / 15% / 15%。整理后共 2439 张：训练集 1706（CT 788 / T 918）、验证集 365（CT 169 / T 196）、测试集 368（CT 170 / T 198）。

## 6. 模型训练命令

```bash
# E1 轻量 CNN 基线（从零训练）
python src/train.py --run-name E1_baseline_cnn --arch simple_cnn --img-size 128 \
    --epochs 15 --batch-size 32 --lr 1e-3 --optimizer adam --weight-decay 0 \
    --scheduler cosine --aug 0

# E2 MobileNetV2 冻结主干，仅训练分类头
python src/train.py --run-name E2_mobilenet_frozen --arch mobilenet_v2 --img-size 224 \
    --epochs 10 --batch-size 32 --lr 1e-3 --optimizer adam --weight-decay 0 \
    --scheduler cosine --aug 0 --freeze-backbone

# E3 MobileNetV2 全量微调（最终模型，同时另存 models/best_model.pth）
python src/train.py --run-name E3_mobilenet_finetune --arch mobilenet_v2 --img-size 224 \
    --epochs 15 --batch-size 48 --lr 3e-4 --optimizer adamw --weight-decay 1e-4 \
    --label-smoothing 0.05 --aug 1 --scheduler cosine --save-best
```

每次训练会在 `runs/<run-name>/` 写入 TensorBoard 事件与 `history.json`，并在 `models/` 保存该实验最佳权重。实测最佳验证准确率：E1 83.56%（Epoch 15）、E2 84.93%（Epoch 6）、E3 99.18%（Epoch 13）。

## 7. 模型评估命令

```bash
python src/evaluate.py --checkpoint models/best_model.pth --split test --out-dir results
```

输出 `results/metrics.json`、`results/test_predictions.csv` 与 `results/confusion_matrix.png`。实测测试集结果：Accuracy 99.46%、Macro Precision / Recall / F1 均为 0.9945，CPU 单图 19.6 ms，GPU 单图 6.58 ms。

## 8. TensorBoard 启动命令

```bash
tensorboard --logdir runs --port 6006
# 浏览器访问 http://localhost:6006，可对比 E1 / E2 / E3 的 Loss、Accuracy、F1 与 LearningRate
```

## 9. 单张图片推理

```bash
python src/predict.py --image dataset/samples/CT_01_xxx.jpg --checkpoint models/best_model.pth
python src/predict.py --dir dataset/test/CT
```

## 10. 前端启动命令

```bash
python src/app.py
# 浏览器访问 http://127.0.0.1:5000
```

页面功能：拖拽 / 选择 / 摄像头拍照上传 → 格式与大小校验（JPG/PNG/BMP/WEBP，≤ 8 MB）→ 图片预览 → 调用 `POST /predict` → 显示预测类别、中文类别、置信度、Top-3、推理耗时、模型版本；支持“重新选择”“再次预测”以及加载中 / 成功 / 失败状态提示；页面底部展示模型信息、数据说明与示例图片（可点击直接预测）。

接口一览：

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| GET | `/` | 前端页面 |
| POST | `/predict` | 上传图片并推理，返回 JSON |
| GET | `/health` | 服务与模型状态 |
| GET | `/model-info` | 模型名称、版本、输入尺寸、类别、参数量 |
| GET | `/api/samples` | 示例图片列表 |

## 11. 模型文件说明

| 文件 | 说明 |
| --- | --- |
| `models/best_model.pth` | 最佳权重（E3 全量微调，Epoch 13，val acc 99.18%），字典包含 `arch`、`class_names`、`img_size`、`model_state_dict`、`best_val_acc`、`best_epoch`、`config` |
| 模型结构 | MobileNetV2（ImageNet 预训练），`classifier = Dropout(0.3) + Linear(1280, 2)` |
| 输入 | RGB，Resize 224×224，ImageNet 均值/方差归一化 |
| 参数量 | 2,226,434（约 2.23 M） |

加载方式见 `src/model.py` 的 `load_model()`：`python src/app.py` 或 `python src/predict.py` 启动时自动加载，模型缺失会直接报错终止。

## 12. 已知问题

- 数据集为游戏截图，连续帧之间高度相似；虽然已用 dHash 去重（去除 3915 张近似重复），随机划分后仍有少量测试图片与训练图片场景相近，99.46% 的测试准确率应理解为该数据分布下的上限参考。
- 二分类任务只有 2 个类别，Top-3 实际展示全部 2 个类别（前端已给出说明）。
- 首次调用 GPU 推理包含 CUDA 上下文与算子预热，耗时约 160–200 ms；预热后 GPU 单图约 6.6 ms、CPU 约 19.6 ms。
- 摄像头拍照依赖浏览器授权，且仅在 `localhost` 或 HTTPS 环境下可用。
- `src/system_test.py` 需要额外安装 `playwright` 并依赖本机 Chrome，仅用于自动化测试与截图，不影响系统运行。
>>>>>>> 98a3533 (first commit)
