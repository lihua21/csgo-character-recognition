"""数据准备：把 Roboflow 导出的 YOLO 目标检测数据集整理为 CT / T 二分类数据集。

处理流程：
1. 读取 YOLO 标签，以图中出现次数最多的类别作为整图类别（0=CT, 1=T）；
2. 按文件 MD5 去除完全重复图片；
3. 按 dHash 感知哈希去除近似重复图片（Roboflow 对每张原图做过 3 份增强，避免同一原图
   的不同增强版本分别进入训练集与测试集造成数据泄漏）；
4. 按类别分层、固定随机种子划分 train / val / test = 70% / 15% / 15%；
5. 复制图片到 dataset/<split>/<class>/，写出 dataset/dataset_manifest.csv 与样例图。

用法（在项目根目录执行）：
    python src/prepare_data.py --raw-dir "../CSGO TRAIN YOLO V5" --out-dir dataset
"""
import argparse
import csv
import hashlib
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = {0: "CT", 1: "T"}
RAW_SPLITS = ["train", "valid", "test"]


def md5_of_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path, hash_size=8):
    """64 位差值哈希：缩放到 (hash_size+1, hash_size) 灰度图后比较相邻像素。"""
    img = Image.open(path).convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def collect_samples(raw_dir):
    """扫描 YOLO 数据集，返回 [(img_path, class_name, source_split)]。"""
    samples, skipped_empty = [], 0
    for split in RAW_SPLITS:
        img_dir = raw_dir / split / "images"
        lbl_dir = raw_dir / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                skipped_empty += 1
                continue
            ids = []
            for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    ids.append(int(float(parts[0])))
            if not ids:
                skipped_empty += 1
                continue
            main_id = Counter(ids).most_common(1)[0][0]
            if main_id not in CLASS_NAMES:
                skipped_empty += 1
                continue
            samples.append((img_path, CLASS_NAMES[main_id], split))
    return samples, skipped_empty


def dedupe(samples, near_threshold=3):
    """MD5 精确去重 + dHash 近似去重，返回 (保留列表, 统计信息)。"""
    kept, seen_md5 = [], {}
    dup_exact = 0
    for img_path, cls, split in samples:
        digest = md5_of_file(img_path)
        if digest in seen_md5:
            dup_exact += 1
            continue
        seen_md5[digest] = img_path
        kept.append([img_path, cls, split, digest, dhash(img_path)])

    # 近似去重：同一类别内 dHash 汉明距离 <= 阈值视为同一原图的增强版本
    dup_near = 0
    if near_threshold >= 0:
        final = []
        by_class = defaultdict(list)
        for item in kept:
            by_class[item[1]].append(item)
        for cls, items in by_class.items():
            hashes = np.array([it[4] for it in items], dtype=np.uint64)
            dropped = np.zeros(len(items), dtype=bool)
            for i in range(len(items)):
                if dropped[i]:
                    continue
                xor = np.bitwise_xor(hashes[i + 1:], hashes[i])
                dist = np.bitwise_count(xor) if hasattr(np, "bitwise_count") else np.array(
                    [bin(int(x)).count("1") for x in xor]
                )
                close = np.where(dist <= near_threshold)[0] + i + 1
                dropped[close] = True
                dup_near += len(close)
            for j, it in enumerate(items):
                if not dropped[j]:
                    final.append(it)
        kept = final

    stats = {
        "input": len(samples),
        "dup_exact": dup_exact,
        "dup_near": dup_near,
        "kept": len(kept),
    }
    return kept, stats


def stratified_split(kept, ratios=(0.70, 0.15, 0.15), seed=42):
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for it in kept:
        by_class[it[1]].append(it)

    assignment = []
    for cls in sorted(by_class):
        items = by_class[cls][:]
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        for i, it in enumerate(items):
            if i < n_train:
                split = "train"
            elif i < n_train + n_val:
                split = "val"
            else:
                split = "test"
            assignment.append((it, split))
    return assignment


def main():
    parser = argparse.ArgumentParser(description="整理 CSGO CT/T 二分类数据集")
    parser.add_argument("--raw-dir", default="../CSGO TRAIN YOLO V5", help="原始 YOLO 数据集目录")
    parser.add_argument("--out-dir", default="dataset", help="输出分类数据集目录")
    parser.add_argument("--near-threshold", type=int, default=3,
                        help="dHash 汉明距离阈值，<=该值视为近似重复；-1 表示关闭")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=12, help="导出到 dataset/samples 的样例图数量")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"原始数据目录不存在: {raw_dir.resolve()}")

    samples, skipped = collect_samples(raw_dir)
    print(f"[1/5] 扫描原始图片: {len(samples)} 张（跳过无标签/空标签 {skipped} 张）")

    kept, stats = dedupe(samples, near_threshold=args.near_threshold)
    print(f"[2/5] 去重: 输入 {stats['input']}，MD5 完全重复 {stats['dup_exact']}，"
          f"dHash 近似重复 {stats['dup_near']}，保留 {stats['kept']}")

    assignment = stratified_split(kept, seed=args.seed)
    print(f"[3/5] 分层划分完成: " + ", ".join(
        f"{s}={sum(1 for _, sp in assignment if sp == s)}" for s in ("train", "val", "test")))

    # 清空旧的划分目录后重新写入
    for split in ("train", "val", "test"):
        for cls in CLASS_NAMES.values():
            d = out_dir / split / cls
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    rows = []
    for it, split in assignment:
        img_path, cls, source_split, digest, h = it
        dst = out_dir / split / cls / img_path.name
        if dst.exists():
            dst = out_dir / split / cls / f"{img_path.stem}_{digest[:6]}{img_path.suffix}"
        shutil.copy2(img_path, dst)
        rows.append({
            "filename": dst.name,
            "class": cls,
            "class_id": 0 if cls == "CT" else 1,
            "split": split,
            "source_split": source_split,
            "source_file": f"{source_split}/images/{img_path.name}",
            "md5": digest,
            "dhash": f"{h:016x}",
        })

    rows.sort(key=lambda r: (r["split"], r["class_id"], r["filename"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "dataset_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[4/5] 划分清单已写入: {manifest}（{len(rows)} 条记录）")

    # 导出样例图（每类均匀抽取，标注类别到文件名）
    sample_dir = out_dir / "samples"
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    per_class = max(1, args.num_samples // 2)
    for cls in CLASS_NAMES.values():
        pool = [r for r in rows if r["class"] == cls]
        pick = rng.sample(pool, min(per_class, len(pool)))
        for i, r in enumerate(pick, 1):
            shutil.copy2(out_dir / r["split"] / cls / r["filename"],
                         sample_dir / f"{cls}_{i:02d}_{r['filename']}")
    print(f"[5/5] 样例图已导出: {sample_dir}（{len(list(sample_dir.glob('*.jpg')))} 张）")

    # 统计摘要
    summary = Counter((r["split"], r["class"]) for r in rows)
    print("\n类别 / 划分统计:")
    print(f"{'class':<8}{'train':>8}{'val':>8}{'test':>8}{'total':>8}")
    for cls in CLASS_NAMES.values():
        t = summary[("train", cls)]
        v = summary[("val", cls)]
        te = summary[("test", cls)]
        print(f"{cls:<8}{t:>8}{v:>8}{te:>8}{t + v + te:>8}")


if __name__ == "__main__":
    main()
