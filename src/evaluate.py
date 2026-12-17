"""评估脚本：在独立测试集上计算准确率、Precision/Recall/F1、混淆矩阵与单图推理耗时。

用法（项目根目录执行）：
    python src/evaluate.py --checkpoint models/best_model.pth --split test --out-dir results
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from model import CLASS_NAMES, build_transforms, load_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def compute_metrics(y_true, y_pred, class_names):
    n = len(class_names)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class = {}
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "support": int(cm[i, :].sum()),
        }
    acc = float(np.trace(cm) / cm.sum())
    macro = {k: round(float(np.mean([per_class[c][k] for c in class_names])), 4)
             for k in ("precision", "recall", "f1")}
    supports = np.array([per_class[c]["support"] for c in class_names], dtype=float)
    weighted_f1 = float(np.sum(supports * np.array([per_class[c]["f1"] for c in class_names])) / supports.sum())
    return {
        "accuracy": round(acc, 4),
        "macro_precision": macro["precision"],
        "macro_recall": macro["recall"],
        "macro_f1": macro["f1"],
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "num_samples": int(cm.sum()),
        "num_correct": int(np.trace(cm)),
    }


def plot_confusion(cm, class_names, out_path, title="测试集混淆矩阵"):
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=200)
    cm = np.array(cm)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)
    ax.set_xlabel("预测类别", fontsize=11)
    ax.set_ylabel("真实类别", fontsize=11)
    ax.set_title(title, fontsize=13)
    vmax = cm.max() if cm.max() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > vmax * 0.55 else "#1f2937")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def benchmark_latency(model, device, img_size, sample_count=20, repeat=3):
    """单张图片端到端前向耗时（不含网络与磁盘 IO），去掉首次预热。"""
    model = model.to(device).eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(3):  # 预热
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(sample_count):
        for _ in range(repeat):
            t0 = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    return round(float(np.mean(times)), 2), round(float(np.median(times)), 2)


def main():
    parser = argparse.ArgumentParser(description="在独立测试集上评估模型")
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "models" / "best_model.pth"))
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "dataset"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-benchmark", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_model(args.checkpoint, device=str(device))
    class_names = ckpt.get("class_names", CLASS_NAMES)
    img_size = ckpt.get("img_size", 224)
    print(f"加载模型: {args.checkpoint} | arch={ckpt.get('arch')} | img_size={img_size} | classes={class_names}")

    split_dir = Path(args.data_dir) / args.split
    ds = datasets.ImageFolder(str(split_dir), transform=build_transforms(img_size, train=False))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    print(f"评估集: {split_dir}（{len(ds)} 张）")

    y_true, y_pred, rows = [], [], []
    with torch.no_grad():
        offset = 0
        for inputs, labels in loader:
            outputs = model(inputs.to(device))
            probs = torch.softmax(outputs, dim=1).cpu()
            preds = probs.argmax(dim=1)
            for i in range(inputs.size(0)):
                name = ds.samples[offset + i][0]
                true_idx = int(labels[i])
                pred_idx = int(preds[i])
                y_true.append(true_idx)
                y_pred.append(pred_idx)
                rows.append({
                    "filename": Path(name).name,
                    "true": class_names[true_idx],
                    "pred": class_names[pred_idx],
                    "confidence": round(float(probs[i, pred_idx]) * 100, 2),
                    "prob_CT": round(float(probs[i, 0]) * 100, 2),
                    "prob_T": round(float(probs[i, 1]) * 100, 2),
                    "correct": true_idx == pred_idx,
                })
            offset += inputs.size(0)

    metrics = compute_metrics(y_true, y_pred, class_names)
    metrics["checkpoint"] = str(Path(args.checkpoint).as_posix())
    metrics["arch"] = ckpt.get("arch")
    metrics["img_size"] = img_size
    metrics["split"] = args.split
    metrics["best_val_acc"] = ckpt.get("best_val_acc")

    if not args.no_benchmark:
        cpu_ms, cpu_med = benchmark_latency(model, torch.device("cpu"), img_size)
        metrics["latency_cpu_ms_mean"] = cpu_ms
        metrics["latency_cpu_ms_median"] = cpu_med
        if torch.cuda.is_available():
            gpu_ms, gpu_med = benchmark_latency(model, torch.device("cuda"), img_size)
            metrics["latency_gpu_ms_mean"] = gpu_ms
            metrics["latency_gpu_ms_median"] = gpu_med
            metrics["gpu_name"] = torch.cuda.get_device_name(0)

    # 正确 / 错误案例清单（用于报告案例分析）
    correct = [r for r in rows if r["correct"]]
    wrong = [r for r in rows if not r["correct"]]
    metrics["correct_examples"] = correct[:5]
    metrics["wrong_examples"] = wrong[:5]
    metrics["num_wrong"] = len(wrong)

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(out_dir / "test_predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_confusion(metrics["confusion_matrix"], class_names,
                   out_dir / "confusion_matrix.png",
                   title=f"{'测试集' if args.split == 'test' else args.split + '集'}混淆矩阵")

    print("\n===== 评估结果 =====")
    print(f"样本数: {metrics['num_samples']} | 正确: {metrics['num_correct']} | "
          f"Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Macro Precision: {metrics['macro_precision']:.4f} | Macro Recall: {metrics['macro_recall']:.4f} | "
          f"Macro F1: {metrics['macro_f1']:.4f}")
    for c in class_names:
        m = metrics["per_class"][c]
        print(f"  {c}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} support={m['support']}")
    print("混淆矩阵（行=真实，列=预测）:")
    for c, row in zip(class_names, metrics["confusion_matrix"]):
        print(f"  {c}: {row}")
    if "latency_cpu_ms_mean" in metrics:
        print(f"CPU 单图耗时均值: {metrics['latency_cpu_ms_mean']} ms")
    if "latency_gpu_ms_mean" in metrics:
        print(f"GPU 单图耗时均值: {metrics['latency_gpu_ms_mean']} ms ({metrics.get('gpu_name')})")
    print(f"\n结果已写入: {out_dir}")


if __name__ == "__main__":
    main()
