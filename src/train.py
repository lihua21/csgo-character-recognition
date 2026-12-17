"""训练脚本：支持迁移学习 / 冻结主干 / 数据增强，并写入 TensorBoard 日志。

示例（项目根目录执行）：
    # E1 轻量 CNN 基线（从零训练）
    python src/train.py --run-name E1_baseline_cnn --arch simple_cnn --img-size 128 \
        --epochs 15 --batch-size 32 --lr 1e-3 --aug 0 --scheduler cosine

    # E2 MobileNetV2 冻结主干，仅训练分类头
    python src/train.py --run-name E2_mobilenet_frozen --arch mobilenet_v2 --img-size 224 \
        --epochs 10 --batch-size 32 --lr 1e-3 --freeze-backbone --aug 0 --scheduler cosine

    # E3 MobileNetV2 全量微调（最终模型）
    python src/train.py --run-name E3_mobilenet_finetune --arch mobilenet_v2 --img-size 224 \
        --epochs 20 --batch-size 32 --lr 3e-4 --optimizer adamw --weight-decay 1e-4 \
        --label-smoothing 0.05 --aug 1 --scheduler cosine --save-best
"""
import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets

from model import (CLASS_NAMES, build_model, build_transforms, count_parameters,
                   count_trainable_parameters, save_checkpoint, set_trainable_layers)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def macro_f1(y_true, y_pred, num_classes):
    """不依赖 sklearn 的 Macro-F1 计算，避免训练环境额外依赖。"""
    f1s = []
    for c in range(num_classes):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(sum(f1s) / len(f1s))


@torch.no_grad()
def run_eval(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    y_true, y_pred = [], []
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
    return total_loss / total, correct / total, macro_f1(y_true, y_pred, len(CLASS_NAMES))


def parse_args():
    p = argparse.ArgumentParser(description="CSGO CT/T 分类模型训练")
    p.add_argument("--data-dir", default=str(PROJECT_ROOT / "dataset"))
    p.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs"))
    p.add_argument("--models-dir", default=str(PROJECT_ROOT / "models"))
    p.add_argument("--run-name", required=True, help="实验名称，同时作为 runs/ 下的日志目录名")
    p.add_argument("--arch", default="mobilenet_v2", choices=["simple_cnn", "mobilenet_v2", "resnet18"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-acc", type=int, default=1, help="梯度累积步数")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--optimizer", default="adamw", choices=["adam", "adamw", "sgd"])
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--scheduler", default="cosine", choices=["cosine", "none"])
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--aug", type=int, default=1, help="1 启用数据增强，0 关闭")
    p.add_argument("--freeze-backbone", action="store_true", help="冻结主干，仅训练分类头")
    p.add_argument("--unfreeze-ratio", type=float, default=1.0,
                   help="解冻主干末尾的特征层比例（1.0 表示全部解冻）")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--early-stop", type=int, default=0, help="连续多少个 Epoch 无提升后早停，0 表示不早停")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=-1)
    p.add_argument("--save-best", action="store_true",
                   help="训练结束后把最佳权重另存为 models/best_model.pth")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"=== 设备: {device} | 实验: {args.run_name} | 模型: {args.arch} ===")

    data_dir = Path(args.data_dir)
    train_dir, val_dir = data_dir / "train", data_dir / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"找不到训练/验证集目录，请先运行 src/prepare_data.py: {data_dir}")

    train_tf = build_transforms(args.img_size, train=True, aug=bool(args.aug))
    eval_tf = build_transforms(args.img_size, train=False)
    train_ds = datasets.ImageFolder(str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(str(val_dir), transform=eval_tf)
    assert train_ds.classes == CLASS_NAMES, f"类别顺序不一致: {train_ds.classes}"
    print(f"训练集 {len(train_ds)} 张，验证集 {len(val_ds)} 张，类别: {train_ds.classes}")

    # Windows 下多进程 DataLoader 在部分环境会阻塞，默认使用单进程读取
    if args.num_workers >= 0:
        workers = args.num_workers
    else:
        workers = 4 if (device.type == "cuda" and os.name != "nt") else 0
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=workers, pin_memory=device.type == "cuda",
                              drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=workers, pin_memory=device.type == "cuda")

    model = build_model(args.arch, num_classes=len(CLASS_NAMES), pretrained=True, dropout=args.dropout)
    set_trainable_layers(model, args.arch, freeze_backbone=args.freeze_backbone,
                         unfreeze_ratio=args.unfreeze_ratio)
    model = model.to(device)
    total_params, trainable_params = count_parameters(model), count_trainable_parameters(model)
    print(f"参数量: {total_params:,}（可训练 {trainable_params:,}）")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    params = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "adam":
        optimizer = optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == "adamw":
        optimizer = optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = (optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
                 if args.scheduler == "cosine" else None)

    run_dir = Path(args.runs_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir))
    # 记录超参数，便于 TensorBoard 中对照
    writer.add_text("config", json.dumps(vars(args), ensure_ascii=False, indent=2), 0)

    config = {
        "arch": args.arch, "img_size": args.img_size, "epochs": args.epochs,
        "batch_size": args.batch_size, "grad_acc": args.grad_acc, "lr": args.lr,
        "optimizer": args.optimizer, "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing, "scheduler": args.scheduler,
        "aug": bool(args.aug), "freeze_backbone": args.freeze_backbone,
        "unfreeze_ratio": args.unfreeze_ratio, "dropout": args.dropout, "seed": args.seed,
        "train_size": len(train_ds), "val_size": len(val_ds),
        "total_params": total_params, "trainable_params": trainable_params,
    }

    history = []
    best_acc, best_epoch, best_f1, patience = 0.0, 0, 0.0, 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        optimizer.zero_grad()
        for step, (inputs, labels) in enumerate(train_loader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels) / args.grad_acc
            loss.backward()
            if step % args.grad_acc == 0 or step == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()
            train_loss += loss.item() * args.grad_acc * inputs.size(0)
            train_correct += (outputs.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total
        val_loss, val_acc, val_f1 = run_eval(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]

        # TensorBoard：Loss / Accuracy / LearningRate / F1
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("F1/val_macro", val_f1, epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)
        writer.flush()

        improved = val_acc > best_acc
        if improved:
            best_acc, best_epoch, best_f1 = val_acc, epoch, val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if scheduler is not None:
            scheduler.step()

        record = {
            "epoch": epoch, "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
            "val_f1": round(val_f1, 4), "lr": current_lr, "is_best": improved,
        }
        history.append(record)
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val_loss {val_loss:.4f} acc {val_acc:.4f} f1 {val_f1:.4f} | lr {current_lr:.2e}"
              + ("  *best*" if improved else ""))

        if args.early_stop > 0 and patience >= args.early_stop:
            print(f"连续 {args.early_stop} 个 Epoch 验证集无提升，提前结束训练。")
            break

    elapsed = time.time() - t_start
    writer.close()

    # 保存最佳权重
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    if best_epoch > 0:
        model.load_state_dict(best_state)
    run_ckpt = models_dir / f"{args.run_name}.pth"
    save_checkpoint(run_ckpt, model, args.arch, CLASS_NAMES, args.img_size,
                    best_acc, best_epoch, config)
    if args.save_best:
        shutil.copy2(run_ckpt, models_dir / "best_model.pth")
        print(f"最佳模型已保存为: {models_dir / 'best_model.pth'}")

    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump({
            "run_name": args.run_name, "config": config, "history": history,
            "best_val_acc": best_acc, "best_val_f1": best_f1, "best_epoch": best_epoch,
            "elapsed_sec": round(elapsed, 1), "device": str(device),
        }, f, ensure_ascii=False, indent=2)

    print(f"\n训练完成 | 最佳验证准确率 {best_acc:.4f}（Epoch {best_epoch}）| "
          f"Macro-F1 {best_f1:.4f} | 用时 {elapsed:.1f}s")
    print(f"权重: {run_ckpt}\n日志: {run_dir}")


if __name__ == "__main__":
    main()
