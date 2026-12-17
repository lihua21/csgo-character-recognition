"""系统测试脚本：启动 Flask 服务，检查接口（正常/异常输入）并截取前端运行页面。

用法（项目根目录执行，需要 pip install playwright，并使用本机已安装的 Chrome）：
    python src/system_test.py
输出：results/system_test.json、report/figures/fig_frontend.png、report/figures/fig_frontend_error.png
"""
import io
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:5000"
FIG_DIR = PROJECT_ROOT / "report" / "figures"


def http_get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def http_post_file(path, filename, data, field="image"):
    boundary = "----csgo" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(BASE + path, data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def wait_server(timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            code, _ = http_get("/health")
            if code == 200:
                return True
        except Exception:
            time.sleep(1)
    return False


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = PROJECT_ROOT / "results" / "logs" / "app_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    server_log = open(log_path, "w", encoding="utf-8")
    server = subprocess.Popen([sys.executable, "-u", "src/app.py"], cwd=str(PROJECT_ROOT),
                              stdout=server_log, stderr=subprocess.STDOUT)
    results = []
    try:
        if not wait_server():
            raise RuntimeError("Flask 服务启动超时，请查看 results/logs/app_server.log")
        print("服务已启动")

        sample_ct = sorted((PROJECT_ROOT / "dataset" / "samples").glob("CT_*.jpg"))[0]
        sample_t = sorted((PROJECT_ROOT / "dataset" / "samples").glob("T_*.jpg"))[0]

        # 1. 健康检查
        code, body = http_get("/health")
        results.append({"id": "T01", "name": "健康检查 /health", "input": "GET /health",
                        "expected": "HTTP 200 且 model_loaded=true",
                        "actual": f"HTTP {code} {body.decode()}", "pass": code == 200})

        # 2. 模型信息
        code, body = http_get("/model-info")
        info = json.loads(body)
        results.append({"id": "T02", "name": "模型信息 /model-info", "input": "GET /model-info",
                        "expected": "返回模型名称、输入尺寸与类别",
                        "actual": f"HTTP {code} arch={info.get('arch')} input={info.get('input_size')} classes={info.get('classes')}",
                        "pass": code == 200 and info.get("status") == "ready"})

        # 3. 正常图片（CT）
        code, body = http_post_file("/predict", sample_ct.name, sample_ct.read_bytes())
        r = json.loads(body)
        results.append({"id": "T03", "name": "正常 JPG 预测", "input": sample_ct.name,
                        "expected": "HTTP 200，返回 prediction/confidence/top3/latency_ms",
                        "actual": f"HTTP {code} pred={r.get('prediction')} conf={r.get('confidence')}% "
                                  f"top3={[(t['class'], t['score']) for t in r.get('top3', [])]} latency={r.get('latency_ms')}ms",
                        "pass": code == 200 and r.get("success") is True and len(r.get("top3", [])) == 2})

        # 4. 正常图片（T）
        code, body = http_post_file("/predict", sample_t.name, sample_t.read_bytes())
        r = json.loads(body)
        results.append({"id": "T04", "name": "正常 JPG 预测（另一类别）", "input": sample_t.name,
                        "expected": "HTTP 200 并返回置信度", "actual": f"HTTP {code} pred={r.get('prediction')} conf={r.get('confidence')}%",
                        "pass": code == 200 and r.get("success") is True})

        # 5. 不支持的扩展名
        code, body = http_post_file("/predict", "note.txt", b"hello world")
        results.append({"id": "T05", "name": "不支持的文件类型", "input": "note.txt",
                        "expected": "HTTP 400 并提示格式错误", "actual": f"HTTP {code} {body.decode()}",
                        "pass": code == 400})

        # 6. 伪造扩展名（文本改名为 jpg）
        code, body = http_post_file("/predict", "fake.jpg", b"this is not an image")
        results.append({"id": "T06", "name": "伪造扩展名文件", "input": "fake.jpg（文本内容）",
                        "expected": "HTTP 400 并提示无法解析图片", "actual": f"HTTP {code} {body.decode()}",
                        "pass": code == 400})

        # 7. 空文件
        code, body = http_post_file("/predict", "empty.jpg", b"")
        results.append({"id": "T07", "name": "空文件", "input": "empty.jpg（0 字节）",
                        "expected": "HTTP 400 并提示文件为空", "actual": f"HTTP {code} {body.decode()}",
                        "pass": code == 400})

        # 8. 超过 8MB
        code, body = http_post_file("/predict", "big.jpg", b"\xff\xd8" + b"0" * (9 * 1024 * 1024))
        results.append({"id": "T08", "name": "文件过大", "input": "big.jpg（9 MB）",
                        "expected": "HTTP 413 并提示文件过大", "actual": f"HTTP {code} {body.decode()}",
                        "pass": code == 413})

        # 9. 尺寸过小
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (128, 128, 128)).save(buf, format="JPEG")
        code, body = http_post_file("/predict", "tiny.jpg", buf.getvalue())
        results.append({"id": "T09", "name": "图片尺寸过小", "input": "tiny.jpg（16×16）",
                        "expected": "HTTP 400 并提示尺寸过小", "actual": f"HTTP {code} {body.decode()}",
                        "pass": code == 400})

        # 10. 缺少图片字段
        code, body = http_post_file("/predict", "x.jpg", b"123", field="file")
        results.append({"id": "T10", "name": "缺少 image 字段", "input": "POST /predict（字段名 file）",
                        "expected": "HTTP 400 并提示缺少图片字段", "actual": f"HTTP {code} {body.decode()}",
                        "pass": code == 400})

        # 11. 示例图片接口
        code, body = http_get("/api/samples")
        samples = json.loads(body).get("samples", [])
        results.append({"id": "T11", "name": "示例图片列表", "input": "GET /api/samples",
                        "expected": "返回样例列表", "actual": f"HTTP {code} 数量={len(samples)}",
                        "pass": code == 200 and len(samples) >= 10})

        # 前端页面截图
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(channel="chrome", headless=True)
                page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
                page.goto(BASE, wait_until="networkidle")
                page.wait_for_timeout(1200)
                page.screenshot(path=str(FIG_DIR / "fig_frontend_init.png"), full_page=True)
                page.set_input_files("#fileInput", str(sample_ct))
                page.wait_for_timeout(600)
                page.click("#predictBtn")
                page.wait_for_selector("#resultContent:not([hidden])", timeout=15000)
                page.wait_for_timeout(1200)
                page.screenshot(path=str(FIG_DIR / "fig_frontend.png"), full_page=True)
                print("前端截图完成")

                # 异常输入截图：上传伪造 jpg，触发错误提示
                fake = PROJECT_ROOT / "results" / "_fake_upload.jpg"
                fake.write_bytes(b"not an image")
                page.set_input_files("#fileInput", str(fake))
                page.wait_for_timeout(500)
                page.click("#predictBtn")
                page.wait_for_selector("#resultError:not([hidden])", timeout=15000)
                page.wait_for_timeout(600)
                page.screenshot(path=str(FIG_DIR / "fig_frontend_error.png"), full_page=True)
                fake.unlink(missing_ok=True)
                browser.close()
        except Exception as e:  # 截图失败不影响接口测试结论
            print("前端截图失败（不影响接口测试）:", e)

        with open(PROJECT_ROOT / "results" / "system_test.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        for r in results:
            print(f"{r['id']} {'PASS' if r['pass'] else 'FAIL'} | {r['name']} | {r['actual']}")
        print(f"通过 {sum(1 for r in results if r['pass'])}/{len(results)} 项")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except Exception:
            server.kill()
        server_log.close()


if __name__ == "__main__":
    main()
