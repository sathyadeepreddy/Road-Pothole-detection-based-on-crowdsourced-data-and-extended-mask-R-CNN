// The deployed checkpoint expects normalized RGB and a square, padded input.
const SIZE = 640;
const runtimeBase = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
let sessionPromise;
async function loadModel() {
  if (!window.ort)
    throw new Error(
      "The detection engine could not load. Check your connection and refresh.",
    );
  if (!sessionPromise) {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = runtimeBase;
    const local =
      location.hostname.endsWith(".hf.space") ||
      ["localhost", "127.0.0.1"].includes(location.hostname);
    const model = local
      ? "./best.onnx"
      : "https://huggingface.co/spaces/sathyadeepreddy/potholeai-sathyadeepreddy/resolve/2c7ad79eb586400e6c9597147e74e6fbb4e5a8a9/best.onnx";
    sessionPromise = ort.InferenceSession.create(model, {
      executionProviders: ["wasm"],
    }).catch(() => {
      sessionPromise = null;
      throw new Error(
        "Model download failed. Check the connection and try again.",
      );
    });
  }
  return sessionPromise;
}
function letterbox(source, w, h) {
  const scale = Math.min(SIZE / w, SIZE / h),
    nw = Math.round(w * scale),
    nh = Math.round(h * scale),
    padX = (SIZE - nw) / 2,
    padY = (SIZE - nh) / 2;
  const c = document.createElement("canvas");
  c.width = SIZE;
  c.height = SIZE;
  const cx = c.getContext("2d", { willReadFrequently: true });
  cx.fillStyle = "rgb(114,114,114)";
  cx.fillRect(0, 0, SIZE, SIZE);
  cx.drawImage(source, padX, padY, nw, nh);
  const pixels = cx.getImageData(0, 0, SIZE, SIZE).data,
    chw = SIZE * SIZE,
    data = new Float32Array(3 * chw);
  for (let i = 0; i < chw; i++) {
    data[i] = pixels[i * 4] / 255;
    data[chw + i] = pixels[i * 4 + 1] / 255;
    data[2 * chw + i] = pixels[i * 4 + 2] / 255;
  }
  return {
    tensor: new ort.Tensor("float32", data, [1, 3, SIZE, SIZE]),
    scale,
    padX,
    padY,
  };
}
function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1),
    y1 = Math.max(a.y1, b.y1),
    x2 = Math.min(a.x2, b.x2),
    y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1),
    aa = (a.x2 - a.x1) * (a.y2 - a.y1),
    bb = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (aa + bb - inter + 1e-7);
}
function nms(items, threshold = 0.45) {
  items.sort((a, b) => b.confidence - a.confidence);
  const keep = [];
  while (items.length) {
    const a = items.shift();
    keep.push(a);
    for (let i = items.length - 1; i >= 0; i--)
      if (iou(a, items[i]) > threshold) items.splice(i, 1);
  }
  return keep;
}
async function infer(source, w, h, conf) {
  const s = await loadModel(),
    prep = letterbox(source, w, h),
    feeds = { [s.inputNames[0]]: prep.tensor };
  const outputs = await s.run(feeds),
    out = outputs[s.outputNames[0]],
    dims = out.dims.slice(1),
    raw = out.data;
  let rows, features;
  if (dims.length !== 2)
    throw new Error("Unexpected ONNX output shape: " + out.dims.join("×"));
  if (dims[0] <= 256 && dims[1] > dims[0]) {
    features = dims[0];
    rows = dims[1];
  } else {
    rows = dims[0];
    features = dims[1];
  }
  if (features < 5)
    throw new Error(
      "The ONNX model output does not contain YOLOv8 box and class scores.",
    );
  const transposed = dims[0] <= 256 && dims[1] > dims[0],
    candidates = [];
  for (let r = 0; r < rows; r++) {
    const get = (j) => (transposed ? raw[j * rows + r] : raw[r * features + j]);
    let best = 0,
      classId = 0;
    for (let j = 4; j < features; j++) {
      const v = get(j);
      if (v > best) {
        best = v;
        classId = j - 4;
      }
    }
    if (best < conf) continue;
    const cx = get(0),
      cy = get(1),
      bw = get(2),
      bh = get(3);
    const x1 = Math.max(0, Math.min(w, (cx - bw / 2 - prep.padX) / prep.scale));
    const y1 = Math.max(0, Math.min(h, (cy - bh / 2 - prep.padY) / prep.scale));
    const x2 = Math.max(0, Math.min(w, (cx + bw / 2 - prep.padX) / prep.scale));
    const y2 = Math.max(0, Math.min(h, (cy + bh / 2 - prep.padY) / prep.scale));
    if (x2 > x1 && y2 > y1)
      candidates.push({
        x1,
        y1,
        x2,
        y2,
        confidence: best,
        class_id: classId,
        label: "Pothole",
      });
  }
  const detections = nms(candidates).slice(0, 100);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(source, 0, 0, w, h);
  const line = Math.max(2, Math.round(Math.min(w, h) / 300));
  ctx.lineWidth = line;
  ctx.font = `bold ${Math.max(14, Math.round(Math.min(w, h) / 35))}px sans-serif`;
  detections.forEach((d) => {
    const bw = d.x2 - d.x1,
      bh = d.y2 - d.y1,
      label = `Pothole ${(d.confidence * 100).toFixed(0)}%`;
    ctx.strokeStyle = "#ffd14a";
    ctx.fillStyle = "#ffd14a";
    ctx.lineWidth = line;
    ctx.strokeRect(d.x1, d.y1, bw, bh);
    const tw = ctx.measureText(label).width + 10,
      th = Math.max(22, Math.round(Math.min(w, h) / 25)),
      ty = Math.max(th, d.y1);
    ctx.fillRect(d.x1, ty - th, tw, th);
    ctx.fillStyle = "#171815";
    ctx.fillText(label, d.x1 + 5, ty - 5);
  });
  return { detections, annotated: canvas.toDataURL("image/jpeg", 0.9) };
}
