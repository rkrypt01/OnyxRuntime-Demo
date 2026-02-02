

// Configure ONNX to look for the WASM file in the root (public folder)
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.16.3/dist/";

ort.env.wasm.numThreads = 1; 
ort.env.wasm.simd = false;   
ort.env.wasm.proxy = false;

// Configuration
const MODEL_PATH = '/mobilenetv2.onnx'; 
const DATASET_PATH = '/dataset/';       
const TARGET_SIZE = 224;

let session = null;
let labels = [];

// DOM Elements
const statusEl = document.getElementById('status-indicator');
const uploadInput = document.getElementById('image-upload');
const classifyBtn = document.getElementById('btn-classify');
const batchBtn = document.getElementById('btn-batch');
const displayImg = document.getElementById('display-image');
const placeholder = document.getElementById('placeholder-text');

async function init() {
    updateStatus('INITIALIZING ENV...', 'processing');
    
    try {
        // Load Labels
        const labelReq = await fetch('https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json');
        labels = await labelReq.json();

        // Load Model
        session = await ort.InferenceSession.create(MODEL_PATH, { executionProviders: ['wasm'] });
        
        updateStatus('NODE SYSTEM READY', 'ready');
        classifyBtn.disabled = false;
        console.log("Model Loaded via NPM");
    } catch (e) {
        updateStatus('LOAD ERROR', 'idle');
        console.error(e);
        alert("Error. check console. Ensure .onnx and .wasm files are in /public");
    }
}

// --- Helper: Image to Tensor ---
async function imageToTensor(imageElement) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    canvas.width = TARGET_SIZE;
    canvas.height = TARGET_SIZE;
    ctx.drawImage(imageElement, 0, 0, TARGET_SIZE, TARGET_SIZE);
    
    const { data } = ctx.getImageData(0, 0, TARGET_SIZE, TARGET_SIZE);
    const float32Data = new Float32Array(3 * TARGET_SIZE * TARGET_SIZE);
    
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];

    for (let i = 0; i < data.length / 4; i++) {
        const r = data[i * 4] / 255;
        const g = data[i * 4 + 1] / 255;
        const b = data[i * 4 + 2] / 255;

        float32Data[i] = (r - mean[0]) / std[0]; 
        float32Data[TARGET_SIZE * TARGET_SIZE + i] = (g - mean[1]) / std[1]; 
        float32Data[2 * TARGET_SIZE * TARGET_SIZE + i] = (b - mean[2]) / std[2]; 
    }

    return new ort.Tensor('float32', float32Data, [1, 3, TARGET_SIZE, TARGET_SIZE]);
}

// --- Helper: Inference ---
async function runInference(imageElement) {
    const inputTensor = await imageToTensor(imageElement);
    const start = performance.now();
    
    // Note: 'input' is the standard input name for MobileNet.
    const feeds = { input: inputTensor }; 
    const results = await session.run(feeds);
    
    const end = performance.now();
    const outputData = results[Object.keys(results)[0]].data;
    const { index, value } = softmax(outputData);
    
    return {
        class: labels[index] || `Unknown (${index})`,
        confidence: (value * 100).toFixed(1),
        time: (end - start).toFixed(2)
    };
}

function softmax(data) {
    let maxVal = -Infinity;
    let maxIdx = 0;
    for(let i=0; i<data.length; i++) {
        if(data[i] > maxVal) { maxVal = data[i]; maxIdx = i; }
    }
    return { index: maxIdx, value: 1.0 };
}

// --- Event Listeners ---
uploadInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        displayImg.src = URL.createObjectURL(file);
        displayImg.style.display = 'block';
        placeholder.style.display = 'none';
        ['res-class', 'res-conf', 'res-time'].forEach(id => document.getElementById(id).innerText = "---");
    }
});

classifyBtn.addEventListener('click', async () => {
    if (!displayImg.src) return;
    updateStatus('PROCESSING...', 'processing');
    setTimeout(async () => {
        const result = await runInference(displayImg);
        document.getElementById('res-class').innerText = result.class.toUpperCase();
        document.getElementById('res-conf').innerText = result.confidence + "%";
        document.getElementById('res-time').innerText = result.time + "ms";
        updateStatus('COMPLETE', 'idle');
    }, 50);
});

batchBtn.addEventListener('click', async () => {
    const count = parseInt(document.getElementById('batch-input').value);
    const grid = document.getElementById('batch-grid');
    grid.innerHTML = '';
    let totalTime = 0;
    let totalConf = 0;
    
    updateStatus(`BATCH RUN: ${count}`, 'processing');

    for (let i = 0; i < count; i++) {
        const randomId = Math.floor(Math.random() * 2000) + 1;
        const imgPath = `${DATASET_PATH}image_${randomId}.jpg`;
        const img = new Image();
        img.crossOrigin = "Anonymous";
        img.src = imgPath;
        
        await new Promise(r => { img.onload = r; img.onerror = r; });
        if (!img.complete || img.naturalWidth === 0) continue;

        const result = await runInference(img);
        totalTime += parseFloat(result.time);
        totalConf += parseFloat(result.confidence);
        
        const item = document.createElement('div');
        item.className = 'log-item';
        item.innerHTML = `<img src="${imgPath}"><span>${result.class.substring(0,8)}..</span><span>${result.confidence}%</span><span>${result.time}ms</span>`;
        grid.appendChild(item);
        grid.scrollTop = grid.scrollHeight;
    }

    document.getElementById('avg-conf').innerText = (totalConf / count).toFixed(1) + "%";
    document.getElementById('avg-time').innerText = (totalTime / count).toFixed(1) + "ms";
    document.getElementById('total-time').innerText = totalTime.toFixed(0) + "ms";
    updateStatus('BATCH COMPLETE', 'idle');
});

function updateStatus(text, state) {
    statusEl.innerText = text;
    statusEl.className = `status ${state}`;
}

// Start
init();