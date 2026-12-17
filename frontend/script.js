/* CSGO 人物识别系统前端逻辑：文件校验、预览、调用后端 /predict 并渲染结果 */
const ALLOWED_EXT = ['.jpg', '.jpeg', '.png', '.bmp', '.webp'];
const MAX_SIZE = 8 * 1024 * 1024; // 与后端 MAX_CONTENT_LENGTH 保持一致

let currentFile = null;
let modelReady = false;
let predicting = false;
let cameraStream = null;
let previewUrl = null;

const $ = (id) => document.getElementById(id);

document.addEventListener('DOMContentLoaded', () => {
    bindEvents();
    loadModelInfo();
    loadSamples();
});

/* ---------------- 模型信息 ---------------- */
async function loadModelInfo() {
    try {
        const res = await fetch('/model-info');
        const info = await res.json();
        if (!res.ok || info.status !== 'ready') throw new Error('模型未就绪');
        modelReady = true;
        $('statusDot').className = 'status-dot ok';
        $('statusText').textContent = `模型已加载：${info.model_version}`;
        $('infoArch').textContent = info.arch;
        $('infoInput').textContent = `${info.input_size} × ${info.input_size}`;
        $('infoClasses').textContent = info.classes.join(' / ');
        $('infoValAcc').textContent = `${info.best_val_acc}%`;
        $('infoParams').textContent = `${(info.params / 1e6).toFixed(2)} M`;
        $('infoDevice').textContent = info.device;
    } catch (e) {
        modelReady = false;
        $('statusDot').className = 'status-dot err';
        $('statusText').textContent = '模型加载失败，请检查后端';
        showMessage('无法获取模型信息：' + e.message, 'error');
    }
    updatePredictBtn();
}

/* ---------------- 示例图片 ---------------- */
async function loadSamples() {
    const box = $('samples');
    try {
        const res = await fetch('/api/samples');
        const data = await res.json();
        if (!data.samples || data.samples.length === 0) {
            box.innerHTML = '<p class="info-text">未找到示例图片。</p>';
            return;
        }
        box.innerHTML = '';
        data.samples.forEach((s) => {
            const item = document.createElement('div');
            item.className = 'sample-item';
            item.title = `点击使用示例图片：${s.label}`;
            const img = document.createElement('img');
            img.src = `/samples/${encodeURIComponent(s.name)}`;
            img.alt = s.label;
            const tag = document.createElement('span');
            tag.className = 'sample-tag';
            tag.textContent = s.label;
            item.appendChild(img);
            item.appendChild(tag);
            item.addEventListener('click', () => useSample(s.name));
            box.appendChild(item);
        });
    } catch (e) {
        box.innerHTML = '<p class="info-text">示例图片加载失败。</p>';
    }
}

async function useSample(name) {
    try {
        const res = await fetch(`/samples/${encodeURIComponent(name)}`);
        const blob = await res.blob();
        handleFile(new File([blob], name, { type: blob.type || 'image/jpeg' }));
    } catch (e) {
        showMessage('示例图片加载失败：' + e.message, 'error');
    }
}

/* ---------------- 事件绑定 ---------------- */
function bindEvents() {
    const dropZone = $('dropZone');
    const fileInput = $('fileInput');

    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
    });
    $('selectBtn').addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) handleFile(e.target.files[0]);
        fileInput.value = '';
    });

    ['dragenter', 'dragover'].forEach((evt) => dropZone.addEventListener(evt, (e) => {
        e.preventDefault(); dropZone.classList.add('dragover');
    }));
    ['dragleave', 'drop'].forEach((evt) => dropZone.addEventListener(evt, (e) => {
        e.preventDefault(); dropZone.classList.remove('dragover');
    }));
    dropZone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files && files.length > 0) handleFile(files[0]);
    });

    $('resetBtn').addEventListener('click', resetFile);
    $('predictBtn').addEventListener('click', predict);

    $('cameraBtn').addEventListener('click', openCamera);
    $('closeCameraBtn').addEventListener('click', closeCamera);
    $('captureBtn').addEventListener('click', capturePhoto);
}

/* ---------------- 文件校验与预览 ---------------- */
function validateFile(file) {
    const name = (file.name || '').toLowerCase();
    const ext = name.slice(name.lastIndexOf('.'));
    if (!ALLOWED_EXT.includes(ext)) {
        return `不支持的文件格式 ${ext || '(无扩展名)'}，仅支持 JPG / PNG / BMP / WEBP`;
    }
    if (file.size === 0) return '文件为空，请重新选择';
    if (file.size > MAX_SIZE) {
        return `文件过大（${(file.size / 1024 / 1024).toFixed(1)} MB），单张图片不能超过 8 MB`;
    }
    return null;
}

function handleFile(file) {
    const err = validateFile(file);
    if (err) {
        showMessage(err, 'error');
        return;
    }
    currentFile = file;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);

    const img = $('previewImage');
    img.hidden = false;
    $('previewError').hidden = true;
    img.onerror = () => {
        img.hidden = true;
        $('previewError').hidden = false;
    };
    img.src = previewUrl;
    $('fileName').textContent = file.name;
    $('fileSize').textContent = formatSize(file.size);
    $('previewWrap').hidden = false;
    $('dropZone').hidden = true;
    $('resetBtn').hidden = false;
    $('predictBtn').textContent = '开始预测';
    clearResult();
    clearMessage();
    updatePredictBtn();
}

function resetFile() {
    currentFile = null;
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
    $('previewImage').removeAttribute('src');
    $('previewImage').hidden = false;
    $('previewError').hidden = true;
    $('previewWrap').hidden = true;
    $('dropZone').hidden = false;
    $('resetBtn').hidden = true;
    $('predictBtn').textContent = '开始预测';
    clearResult();
    clearMessage();
    updatePredictBtn();
}

function updatePredictBtn() {
    $('predictBtn').disabled = !(currentFile && modelReady && !predicting);
}

function formatSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

/* ---------------- 调用后端推理 ---------------- */
async function predict() {
    if (!currentFile || predicting || !modelReady) return;
    predicting = true;
    updatePredictBtn();

    clearResult();
    $('resultLoading').hidden = false;

    const formData = new FormData();
    formData.append('image', currentFile);

    try {
        const res = await fetch('/predict', { method: 'POST', body: formData });
        let data = null;
        try { data = await res.json(); } catch (_) { /* 非 JSON 响应 */ }
        if (!res.ok || !data || data.success === false) {
            throw new Error((data && data.error) || `服务端返回错误（HTTP ${res.status}）`);
        }
        showResult(data);
    } catch (e) {
        showError('预测失败：' + e.message);
    } finally {
        predicting = false;
        $('resultLoading').hidden = true;
        $('predictBtn').textContent = '再次预测';
        updatePredictBtn();
    }
}

function showResult(data) {
    $('resultEmpty').hidden = true;
    $('resultError').hidden = true;
    $('resultContent').hidden = false;

    const cls = data.prediction;
    const clsEl = $('resultClass');
    clsEl.textContent = cls;
    clsEl.className = 'pred-class ' + cls.toLowerCase();
    $('resultClassZh').textContent = data.category || '';

    $('resultConfidence').textContent = `${data.confidence}%`;
    $('confFill').style.width = '0%';
    requestAnimationFrame(() => { $('confFill').style.width = `${data.confidence}%`; });

    const list = $('top3List');
    list.innerHTML = '';
    (data.top3 || []).forEach((item, idx) => {
        const row = document.createElement('div');
        row.className = 'top3-item';
        const lower = item.class.toLowerCase();
        const pct = (item.score * 100).toFixed(2);
        row.innerHTML = `
            <span class="top3-rank">Top-${idx + 1}</span>
            <div class="top3-bar"><div class="top3-fill ${lower}" data-width="${pct}%"></div></div>
            <span class="top3-score">${item.class} ${pct}%</span>`;
        list.appendChild(row);
    });
    requestAnimationFrame(() => {
        list.querySelectorAll('.top3-fill').forEach((el) => { el.style.width = el.dataset.width; });
    });
    $('top3Note').hidden = (data.top3 || []).length >= 3;

    $('resultLatency').textContent = `${data.latency_ms} ms`;
    $('resultModel').textContent = data.model_version;
    $('resultSize').textContent = data.image_size ? `${data.image_size[0]} × ${data.image_size[1]}` : '—';
    $('lowConfNote').hidden = data.confidence >= 70;
}

function showError(msg) {
    $('resultEmpty').hidden = true;
    $('resultContent').hidden = true;
    const el = $('resultError');
    el.textContent = msg;
    el.hidden = false;
}

function clearResult() {
    $('resultContent').hidden = true;
    $('resultError').hidden = true;
    $('resultLoading').hidden = true;
    $('resultEmpty').hidden = false;
}

function showMessage(msg, type) {
    const el = $('message');
    el.textContent = msg;
    el.className = 'message ' + (type || '');
}

function clearMessage() {
    const el = $('message');
    el.textContent = '';
    el.className = 'message';
}

/* ---------------- 摄像头拍照 ---------------- */
async function openCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showMessage('当前浏览器或环境不支持摄像头，请改用上传图片', 'error');
        return;
    }
    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
        $('cameraVideo').srcObject = cameraStream;
        $('cameraModal').hidden = false;
    } catch (e) {
        showMessage('无法访问摄像头：' + e.message, 'error');
    }
}

function closeCamera() {
    if (cameraStream) {
        cameraStream.getTracks().forEach((t) => t.stop());
        cameraStream = null;
    }
    $('cameraVideo').srcObject = null;
    $('cameraModal').hidden = true;
}

function capturePhoto() {
    const video = $('cameraVideo');
    if (!video.videoWidth) { showMessage('摄像头画面尚未就绪', 'error'); return; }
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
        if (!blob) return;
        const file = new File([blob], `camera_${Date.now()}.jpg`, { type: 'image/jpeg' });
        closeCamera();
        handleFile(file);
    }, 'image/jpeg', 0.92);
}
