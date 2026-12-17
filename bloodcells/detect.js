// Pre- and post-processing for the YOLOv8 blood cell detector (ONNX, 640x640 input).
// Kept free of browser code so the same functions can be tested outside the page.

export const CLASS_NAMES = ["Platelets", "RBC", "WBC"];
export const INPUT_SIZE = 640;

// Letterbox: scale the image to fit 640x640 without distortion, pad the rest with grey (114),
// the same way Ultralytics prepares images for this model.
export function letterboxParams(width, height, size = INPUT_SIZE) {
  const scale = Math.min(size / width, size / height);
  const newW = Math.round(width * scale);
  const newH = Math.round(height * scale);
  const padX = (size - newW) / 2;
  const padY = (size - newH) / 2;
  return { scale, newW, newH, padX, padY, left: Math.round(padX - 0.1), top: Math.round(padY - 0.1) };
}

// RGBA pixels of the 640x640 letterboxed image -> float32 CHW tensor data in [0, 1].
export function toCHW(rgba, size = INPUT_SIZE) {
  const area = size * size;
  const out = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    out[i] = rgba[i * 4] / 255;
    out[area + i] = rgba[i * 4 + 1] / 255;
    out[2 * area + i] = rgba[i * 4 + 2] / 255;
  }
  return out;
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

// Model output (1, 4 + classes, N): box centre x, y, width, height, then one score per class.
// Returns boxes in original image pixels after confidence filtering and per-class NMS.
export function decode(output, dims, lb, imgW, imgH, { conf = 0.25, iouThr = 0.5, classes = null, maxDet = 1000 } = {}) {
  const [, rows, n] = dims;
  const nc = rows - 4;
  const cand = [];
  for (let j = 0; j < n; j++) {
    let best = -1, cls = -1;
    for (let c = 0; c < nc; c++) {
      const s = output[(4 + c) * n + j];
      if (s > best) { best = s; cls = c; }
    }
    if (best < conf) continue;
    if (classes && !classes.includes(cls)) continue;
    const cx = output[j], cy = output[n + j], w = output[2 * n + j], h = output[3 * n + j];
    const clip = (v, m) => Math.min(Math.max(v, 0), m);
    cand.push({
      cls, score: best,
      x1: clip((cx - w / 2 - lb.padX) / lb.scale, imgW),
      y1: clip((cy - h / 2 - lb.padY) / lb.scale, imgH),
      x2: clip((cx + w / 2 - lb.padX) / lb.scale, imgW),
      y2: clip((cy + h / 2 - lb.padY) / lb.scale, imgH),
    });
  }
  cand.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const box of cand) {
    if (keep.length >= maxDet) break;
    if (keep.every(k => k.cls !== box.cls || iou(k, box) <= iouThr)) keep.push(box);
  }
  return keep;
}
