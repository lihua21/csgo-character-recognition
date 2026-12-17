"""单张图片推理脚本：加载 best_model.pth，输出预测类别、置信度、Top-K 与推理耗时。

用法（项目根目录执行）：
    python src/predict.py --image dataset/samples/CT_01_xxx.jpg
    python src/predict.py --dir dataset/test/CT
    python src/predict.py --image test.jpg --checkpoint models/best_model.pth --topk 3
"""
import argparse
import glob
import os
import time

import torch
import torch.nn.functional as F
from PIL import Image

from model import CLASS_NAMES, CLASS_NAMES_ZH, build_transforms, load_model


def predict_image(model, class_names, img_size, device, img_path, topk=3):
    transform = build_transforms(img_size, train=False)
    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0].cpu()
    latency_ms = (time.perf_counter() - t0) * 1000
    k = min(topk, len(class_names))
    top_probs, top_idx = torch.topk(probs, k)
    return {
        "predicted": class_names[int(top_idx[0])],
        "confidence": round(float(top_probs[0]) * 100, 2),
        "topk": [{"class": class_names[int(i)], "prob": round(float(p) * 100, 2)}
                 for p, i in zip(top_probs, top_idx)],
        "latency_ms": round(latency_ms, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="CSGO CT/T 二分类单图推理")
    parser.add_argument("--image", type=str, help="单张图片路径")
    parser.add_argument("--dir", type=str, help="批量预测的图片目录")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth")
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()

    if not args.image and not args.dir:
        parser.error("请指定 --image 或 --dir")

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"模型文件不存在: {args.checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.checkpoint, device=str(device))
    class_names = ckpt.get("class_names", CLASS_NAMES)
    img_size = ckpt.get("img_size", 224)
    print(f"模型: {args.checkpoint} | arch={ckpt.get('arch')} | 输入 {img_size}x{img_size} | 类别 {class_names}")

    if args.image:
        if not os.path.exists(args.image):
            raise FileNotFoundError(f"图片不存在: {args.image}")
        result = predict_image(model, class_names, img_size, device, args.image, args.topk)
        print(f"\n图片: {args.image}")
        print(f"预测类别: {result['predicted']}（{CLASS_NAMES_ZH.get(result['predicted'], '')}）")
        print(f"置信度: {result['confidence']:.2f}%")
        print(f"推理耗时: {result['latency_ms']:.2f} ms（{device}）")
        print("Top-K:")
        for i, item in enumerate(result["topk"], 1):
            print(f"  Top-{i}: {item['class']}  {item['prob']:.2f}%")

    if args.dir:
        if not os.path.isdir(args.dir):
            raise FileNotFoundError(f"目录不存在: {args.dir}")
        files = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            files.extend(glob.glob(os.path.join(args.dir, ext)))
        files = sorted(files)
        if not files:
            print(f"目录 {args.dir} 中没有图片")
            return
        print(f"\n批量预测 {len(files)} 张图片:")
        counts = {c: 0 for c in class_names}
        for path in files:
            try:
                r = predict_image(model, class_names, img_size, device, path, args.topk)
            except Exception as e:  # 损坏图片跳过
                print(f"  跳过 {os.path.basename(path)}: {e}")
                continue
            counts[r["predicted"]] += 1
            print(f"  {os.path.basename(path)} -> {r['predicted']} ({r['confidence']:.2f}%, {r['latency_ms']:.1f} ms)")
        print("统计:", counts)


if __name__ == "__main__":
    main()
