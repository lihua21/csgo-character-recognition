"""Flask 后端：启动时加载 models/best_model.pth，提供网页与 JSON 推理接口。

启动（项目根目录执行）：
    python src/app.py
    浏览器访问 http://127.0.0.1:5000
"""
import io
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from model import (CLASS_NAMES, CLASS_NAMES_ZH, build_transforms, count_parameters,
                   load_model)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_FILE_SIZE = 8 * 1024 * 1024  # 8 MB
MIN_SIDE = 32

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE
app.config["JSON_AS_ASCII"] = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL = None
CKPT = None
TRANSFORM = None


def init_model():
    """服务启动时加载一次模型并常驻内存；模型缺失直接抛出异常终止启动。"""
    global MODEL, CKPT, TRANSFORM
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"未找到模型文件 {MODEL_PATH}，请先运行 src/train.py 生成 best_model.pth")
    MODEL, CKPT = load_model(str(MODEL_PATH), device=str(DEVICE))
    img_size = int(CKPT.get("img_size", 224))
    TRANSFORM = build_transforms(img_size, train=False)
    MODEL.eval()
    print(f"[启动] 模型加载成功: {MODEL_PATH.name} | arch={CKPT.get('arch')} | "
          f"input={img_size}x{img_size} | classes={CKPT.get('class_names')} | device={DEVICE}")


def model_info():
    config = CKPT.get("config", {})
    return {
        "model_name": f"{CKPT.get('arch', 'unknown')}",
        "model_version": f"{CKPT.get('arch', 'unknown')}-e{CKPT.get('best_epoch', 0)}",
        "checkpoint": MODEL_PATH.name,
        "arch": CKPT.get("arch"),
        "classes": CKPT.get("class_names", CLASS_NAMES),
        "classes_zh": CLASS_NAMES_ZH,
        "input_size": int(CKPT.get("img_size", 224)),
        "device": str(DEVICE),
        "best_val_acc": round(float(CKPT.get("best_val_acc", 0.0)) * 100, 2),
        "best_epoch": int(CKPT.get("best_epoch", 0)),
        "params": count_parameters(MODEL),
        "train_config": {
            "epochs": config.get("epochs"), "batch_size": config.get("batch_size"),
            "lr": config.get("lr"), "optimizer": config.get("optimizer"),
            "aug": config.get("aug"), "freeze_backbone": config.get("freeze_backbone"),
        },
        "status": "ready",
    }


def error(message, code):
    return jsonify({"success": False, "error": message}), code


@app.errorhandler(413)
def handle_413(_e):
    return error(f"文件过大，单个图片不能超过 {MAX_FILE_SIZE // (1024 * 1024)} MB", 413)


@app.route("/")
def index():
    return send_from_directory(str(FRONTEND_DIR), "index.html")


@app.route("/health", methods=["GET"])
def health():
    ok = MODEL is not None
    return jsonify({"status": "ok" if ok else "model_not_loaded", "model_loaded": ok}), (200 if ok else 503)


@app.route("/model-info", methods=["GET"])
def api_model_info():
    return jsonify(model_info())


@app.route("/api/samples", methods=["GET"])
def api_samples():
    """返回 dataset/samples 下的示例图片列表（文件名以类别开头，如 CT_01_xxx.jpg）。"""
    sample_dir = PROJECT_ROOT / "dataset" / "samples"
    samples = []
    if sample_dir.exists():
        for p in sorted(sample_dir.glob("*.jpg")):
            label = p.name.split("_")[0]
            samples.append({"name": p.name, "label": label})
    return jsonify({"samples": samples})


@app.route("/samples/<path:name>", methods=["GET"])
def sample_file(name):
    return send_from_directory(str(PROJECT_ROOT / "dataset" / "samples"), name)


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return error("模型尚未加载", 503)
    if "image" not in request.files:
        return error("请求中缺少图片字段 image", 400)
    file = request.files["image"]
    if not file or file.filename == "":
        return error("未选择有效文件", 400)

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return error(f"不支持的图片格式 {ext or '(无扩展名)'}，仅支持 JPG / PNG / BMP / WEBP", 400)

    raw = file.read()
    if len(raw) == 0:
        return error("文件为空", 400)
    if len(raw) > MAX_FILE_SIZE:
        return error(f"文件过大，单个图片不能超过 {MAX_FILE_SIZE // (1024 * 1024)} MB", 413)

    t0 = time.perf_counter()
    try:
        image = Image.open(io.BytesIO(raw))
        image.verify()                       # 校验真实图片格式，拦截改扩展名的文本
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError):
        return error("无法解析图片，请确认文件是有效的图片", 400)

    w, h = image.size
    if min(w, h) < MIN_SIDE:
        return error(f"图片尺寸过小（{w}x{h}），最短边需不小于 {MIN_SIDE} 像素", 400)

    try:
        tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            probs = F.softmax(MODEL(tensor), dim=1)[0].cpu()
        latency_ms = (time.perf_counter() - t0) * 1000
    except Exception as e:  # 推理异常
        return error(f"推理失败: {e}", 500)

    class_names = CKPT.get("class_names", CLASS_NAMES)
    k = min(3, len(class_names))
    top_probs, top_idx = torch.topk(probs, k)
    pred_idx = int(top_idx[0])
    info = model_info()
    return jsonify({
        "success": True,
        "prediction": class_names[pred_idx],
        "category": CLASS_NAMES_ZH.get(class_names[pred_idx], class_names[pred_idx]),
        "confidence": round(float(top_probs[0]) * 100, 2),
        "top3": [{"class": class_names[int(i)], "class_zh": CLASS_NAMES_ZH.get(class_names[int(i)], ""),
                  "score": round(float(p), 4)} for p, i in zip(top_probs, top_idx)],
        "probabilities": {class_names[i]: round(float(probs[i]), 4) for i in range(len(class_names))},
        "latency_ms": round(latency_ms, 2),
        "image_size": [w, h],
        "model_version": info["model_version"],
        "model_name": info["model_name"],
    })


if __name__ == "__main__":
    init_model()
    print("CSGO 人物识别系统已启动: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
