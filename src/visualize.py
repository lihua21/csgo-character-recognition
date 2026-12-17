"""生成项目设计报告所需的图表（全部基于真实数据与真实训练日志）。

用法（项目根目录执行）：
    python src/visualize.py
输出：report/figures/*.png
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "report" / "figures"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RUN_COLORS = {"E1": "#8b5cf6", "E2": "#0ea5e9", "E3": "#f97316"}
RUN_LABELS = {
    "E1": "E1 轻量CNN基线",
    "E2": "E2 MobileNetV2 冻结主干",
    "E3": "E3 MobileNetV2 全量微调",
}


def read_manifest():
    with open(PROJECT_ROOT / "dataset" / "dataset_manifest.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- 图1 系统流程
def draw_flow():
    fig, ax = plt.subplots(figsize=(9.6, 4.2), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#eef4fb", ec="#2f6fb0"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    linewidth=1.3, edgecolor=ec, facecolor=fc))
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="center", fontsize=10, weight="bold", color="#12324f")
        ax.text(x + w / 2, y + (h - 0.42) / 2 + 0.02, body, ha="center", va="center", fontsize=8.2,
                color="#334155", linespacing=1.45)

    def arrow(x1, y1, x2, y2, color="#2f6fb0", style="-|>", rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                     linewidth=1.3, color=color, connectionstyle=f"arc3,rad={rad}"))

    # 离线训练链路（上排）
    ax.text(0.05, 4.42, "离线训练链路", fontsize=10.5, weight="bold", color="#0f4c81")
    box(0.1, 2.95, 1.55, 1.15, "原始数据", "Roboflow CS:GO\nYOLO 标注 6408 张", "#eef7ee", "#3a8f4e")
    box(1.95, 2.95, 1.75, 1.15, "数据整理", "多数类标签提取\nMD5+dHash 去重\n分层划分 7:1.5:1.5", "#eef7ee", "#3a8f4e")
    box(4.0, 2.95, 1.65, 1.15, "训练与验证", "PyTorch DataLoader\nMobileNetV2 微调\n固定随机种子", "#eef4fb", "#2f6fb0")
    box(5.95, 2.95, 1.75, 1.15, "日志与权重", "runs/ TensorBoard\nmodels/best_model.pth\n模型配置 JSON", "#fff7ea", "#d97706")
    box(8.0, 2.95, 1.85, 1.15, "评估与测试", "evaluate.py\n指标/混淆矩阵\n错误案例分析", "#fff7ea", "#d97706")

    for x1, x2 in [(1.65, 1.95), (3.70, 4.0), (5.65, 5.95), (7.70, 8.0)]:
        arrow(x1, 3.52, x2, 3.52)

    # 在线推理链路（下排）
    ax.text(0.05, 2.30, "在线推理链路", fontsize=10.5, weight="bold", color="#9a3412")
    box(0.1, 0.55, 1.75, 1.25, "前端页面", "上传/拖拽/摄像头拍照\n格式与大小校验\n图片预览", "#fff1e6", "#ea580c")
    box(2.25, 0.55, 1.85, 1.25, "Flask 接口", "POST /predict\n校验格式与内容\n调用模型推理", "#fff1e6", "#ea580c")
    box(4.5, 0.55, 1.85, 1.25, "模型推理", "Resize 224 + 归一化\nbest_model.pth\nSoftmax 概率", "#fff1e6", "#ea580c")
    box(6.75, 0.55, 1.55, 1.25, "结果返回", "类别 / 置信度\nTop-3 / 耗时\nJSON", "#fff1e6", "#ea580c")
    box(8.6, 0.55, 1.25, 1.25, "页面渲染", "概率条\n再次预测\n异常提示", "#fff1e6", "#ea580c")

    for x1, x2 in [(1.85, 2.25), (4.10, 4.5), (6.35, 6.75), (8.30, 8.6)]:
        arrow(x1, 1.17, x2, 1.17, color="#ea580c")

    # 模型权重从训练指向推理
    arrow(6.8, 2.90, 5.4, 1.85, color="#d97706", rad=-0.18)
    ax.text(6.35, 2.42, "加载 best_model.pth", fontsize=8.4, color="#b45309", ha="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_flow.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 图2 类别分布
def draw_class_dist(rows):
    splits = ["train", "val", "test"]
    classes = ["CT", "T"]
    colors = {"CT": "#3b82f6", "T": "#f59e0b"}
    counts = Counter((r["split"], r["class"]) for r in rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=200,
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    x = np.arange(len(splits))
    w = 0.36
    for i, c in enumerate(classes):
        vals = [counts[(s, c)] for s in splits]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, label=c, color=colors[c], alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 8, str(v), ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["训练集", "验证集", "测试集"])
    ax.set_ylabel("图片数量")
    ax.set_title("各集合类别样本数量", fontsize=11)
    ax.legend(fontsize=8.5, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, max(counts.values()) * 1.18)

    ax2 = axes[1]
    totals = [sum(counts[(s, c)] for c in classes) for s in splits]
    wedges, texts, autotexts = ax2.pie(
        totals, labels=[f"{n}\n({t} 张)" for n, t in zip(["训练集", "验证集", "测试集"], totals)],
        autopct="%1.1f%%", startangle=90, colors=["#3b82f6", "#10b981", "#f97316"],
        textprops={"fontsize": 8.5}, wedgeprops={"edgecolor": "white", "linewidth": 1.2})
    for a in autotexts:
        a.set_color("white")
        a.set_fontsize(8.5)
    ax2.set_title("训练/验证/测试集比例", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_class_dist.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 图3 样例图
def draw_samples():
    sample_dir = PROJECT_ROOT / "dataset" / "samples"
    files = sorted(sample_dir.glob("*.jpg"))
    n = min(12, len(files))
    fig, axes = plt.subplots(2, 6, figsize=(10.2, 4.0), dpi=200)
    for ax, p in zip(axes.flatten(), files[:n]):
        ax.imshow(Image.open(p).convert("RGB"))
        cls = p.name.split("_")[0]
        ax.set_title(f"{cls} 样本 {p.name.split('_')[1]}", fontsize=8.5, color="#111827")
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False,
                                   edgecolor="#3b82f6" if cls == "CT" else "#f59e0b", linewidth=1.6))
    for ax in axes.flatten()[n:]:
        ax.axis("off")
    fig.suptitle("数据集样例图（左 6 张为 CT，右 6 张为 T）", fontsize=11, y=1.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_samples.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 图4 网络结构
def draw_network():
    fig, ax = plt.subplots(figsize=(10.2, 3.3), dpi=200)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    stages = [
        ("输入图像", "3×224×224", "#e0f2fe"),
        ("Conv 3×3\nstride 2", "32×112×112", "#dbeafe"),
        ("倒残差块 ×2", "24×56×56", "#ede9fe"),
        ("倒残差块 ×3", "32×28×28", "#ede9fe"),
        ("倒残差块 ×4", "64×14×14", "#ede9fe"),
        ("倒残差块 ×6", "160×7×7", "#ede9fe"),
        ("Conv 1×1", "1280×7×7", "#dbeafe"),
        ("Global Pool", "1280", "#dcfce7"),
        ("Dropout 0.3\n+ FC", "2 (CT/T)", "#fee2e2"),
    ]
    w, gap, y, h = 1.16, 0.2, 1.05, 1.6
    for i, (name, shape, color) in enumerate(stages):
        x = 0.08 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.1",
                                    linewidth=1.1, edgecolor="#475569", facecolor=color))
        ax.text(x + w / 2, y + h - 0.44, name, ha="center", va="center", fontsize=7.6, weight="bold", color="#1e293b")
        ax.text(x + w / 2, y + 0.36, shape, ha="center", va="center", fontsize=7.0, color="#334155")
        if i < len(stages) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, y + h / 2), (x + w + gap - 0.02, y + h / 2),
                                         arrowstyle="-|>", mutation_scale=9, linewidth=1.0, color="#475569"))
    ax.text(0.1, 0.55, "说明：以 MobileNetV2（ImageNet 预训练）为骨干，替换最后一层全连接为 2 类输出；"
                       "E3 全量微调时全部参数参与训练。", fontsize=8.0, color="#475569")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_network.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 图5 训练曲线
def load_scalars(run_dir, tag):
    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        return [], []
    events = ea.Scalars(tag)
    return [e.step for e in events], [e.value for e in events]


def draw_curves():
    runs_dir = PROJECT_ROOT / "runs"
    run_dirs = [d for d in sorted(runs_dir.iterdir()) if d.is_dir() and d.name[:2] in RUN_COLORS]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.4), dpi=200)
    specs = [
        ("Loss/train", "Loss/val", "Loss 曲线", "Loss", axes[0, 0]),
        ("Accuracy/train", "Accuracy/val", "Accuracy 曲线", "Accuracy", axes[0, 1]),
        ("LearningRate", None, "学习率调度曲线", "Learning Rate", axes[1, 0]),
        ("F1/val_macro", None, "验证集 Macro-F1 曲线", "Macro-F1", axes[1, 1]),
    ]
    for train_tag, val_tag, title, ylabel, ax in specs:
        for d in run_dirs:
            key = d.name[:2]
            color = RUN_COLORS.get(key, "#64748b")
            label = RUN_LABELS.get(key, d.name)
            s, v = load_scalars(d, train_tag)
            if s:
                ax.plot(s, v, "-o", markersize=3, linewidth=1.4, color=color,
                        label=f"{label}（训练）" if val_tag else label)
            if val_tag:
                s2, v2 = load_scalars(d, val_tag)
                if s2:
                    ax.plot(s2, v2, "--s", markersize=3, linewidth=1.4, color=color, alpha=0.75,
                            label=f"{label}（验证）")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=6.6, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_curves.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 图6 正确/错误案例
def draw_cases():
    metrics = json.loads((PROJECT_ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    wrong = metrics.get("wrong_examples", [])[:2]
    correct = metrics.get("correct_examples", [])[:5]
    cases = [("正确", r) for r in correct] + [("错误", r) for r in wrong]
    if not cases:
        return
    fig, axes = plt.subplots(1, len(cases), figsize=(1.75 * len(cases), 2.55), dpi=200)
    if len(cases) == 1:
        axes = [axes]
    for ax, (kind, r) in zip(axes, cases):
        path = PROJECT_ROOT / "dataset" / "test" / r["true"] / r["filename"]
        ax.imshow(Image.open(path).convert("RGB"))
        ax.axis("off")
        color = "#16a34a" if kind == "正确" else "#dc2626"
        ax.set_title(f"{kind}\n真实: {r['true']}\n预测: {r['pred']} ({r['confidence']}%)",
                     fontsize=7.2, color=color)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_cases.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_manifest()
    draw_flow()
    draw_class_dist(rows)
    draw_samples()
    draw_network()
    draw_curves()
    if (PROJECT_ROOT / "results" / "metrics.json").exists():
        draw_cases()
    print("图表已生成:", FIG_DIR)


if __name__ == "__main__":
    main()
