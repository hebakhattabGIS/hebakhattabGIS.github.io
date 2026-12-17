import { CLASS_NAMES, INPUT_SIZE, letterboxParams, toCHW, decode } from "./detect.js";

const COLORS = { Platelets: "#ffd84a", RBC: "#ff6b81", WBC: "#3fd1bd" };
const MODEL_URL = "model/blood-cells-yolov8s.onnx";
const $ = id => document.getElementById(id);

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";

let session = null, image = null, raw = null, boxes = [];

// Class checkboxes
for (const name of CLASS_NAMES) {
  const label = document.createElement("label");
  label.innerHTML = `<input type="checkbox" value="${name}" checked> <span class="dot" style="background:${COLORS[name]}"></span>${name}`;
  $("classes").append(label);
}

function setStatus(text) { $("status").textContent = text; }

// Download the model with progress, then start an ONNX Runtime session.
async function loadModel() {
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`model download failed (${res.status})`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const parts = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (total) setStatus(`Loading the model… ${Math.round(got / total * 100)}%`);
  }
  const bytes = new Uint8Array(got); let off = 0;
  for (const p of parts) { bytes.set(p, off); off += p.length; }
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  setStatus("Model ready. Choose an image to start.");
}

// Run the model once per image; threshold changes only re-filter its output.
async function runModel() {
  const lb = letterboxParams(image.width, image.height);
  const c = new OffscreenCanvas(INPUT_SIZE, INPUT_SIZE);
  const ctx = c.getContext("2d");
  ctx.fillStyle = "rgb(114,114,114)"; ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(image, lb.left, lb.top, lb.newW, lb.newH);
  const pixels = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
  const input = new ort.Tensor("float32", toCHW(pixels), [1, 3, INPUT_SIZE, INPUT_SIZE]);
  setStatus("Detecting cells…");
  const t0 = performance.now();
  const out = await session.run({ [session.inputNames[0]]: input });
  const o = out[session.outputNames[0]];
  raw = { data: o.data, dims: o.dims, lb };
  setStatus(`Done in ${((performance.now() - t0) / 1000).toFixed(1)} s.`);
  render();
}

function selectedClasses() {
  return [...$("classes").querySelectorAll("input:checked")].map(i => CLASS_NAMES.indexOf(i.value));
}

function render() {
  if (!raw) return;
  const classes = selectedClasses();
  boxes = classes.length ? decode(raw.data, raw.dims, raw.lb, image.width, image.height, {
    conf: Number($("conf").value), iouThr: Number($("iou").value), classes,
  }) : [];

  const canvas = $("canvas"), ctx = canvas.getContext("2d");
  canvas.width = image.width; canvas.height = image.height;
  canvas.classList.remove("empty"); $("placeholder").hidden = true;
  ctx.drawImage(image, 0, 0);
  const lw = Math.max(2, Math.round(image.width / 320));
  const fs = Math.max(12, Math.round(image.width / 45));
  ctx.lineWidth = lw; ctx.font = `700 ${fs}px Manrope, Arial, sans-serif`; ctx.textBaseline = "top";
  for (const b of boxes) {
    const name = CLASS_NAMES[b.cls], color = COLORS[name];
    ctx.strokeStyle = color; ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
    const text = [$("showLabels").checked ? name : "", $("showConf").checked ? b.score.toFixed(2) : ""].filter(Boolean).join(" ");
    if (text) {
      const w = ctx.measureText(text).width + 8, h = fs + 6;
      const y = b.y1 - h < 0 ? b.y1 : b.y1 - h;
      ctx.fillStyle = color; ctx.fillRect(b.x1, y, w, h);
      ctx.fillStyle = "#0b1d1c"; ctx.fillText(text, b.x1 + 4, y + 3);
    }
  }

  const counts = Object.fromEntries(classes.map(c => [CLASS_NAMES[c], 0]));
  boxes.forEach(b => counts[CLASS_NAMES[b.cls]]++);
  $("summary").textContent = boxes.length
    ? `${boxes.length} cell${boxes.length === 1 ? "" : "s"} detected.`
    : (classes.length ? "No cells detected. Try lowering the confidence threshold." : "Select at least one cell type.");
  $("counts").innerHTML = Object.entries(counts).map(([n, v]) =>
    `<span class="count"><span class="dot" style="background:${COLORS[n]}"></span>${n}: ${v}</span>`).join("");

  const tbody = $("table").querySelector("tbody");
  tbody.innerHTML = boxes.map(b => `<tr><td>${CLASS_NAMES[b.cls]}</td><td>${b.score.toFixed(3)}</td><td>${Math.round(b.x1)}</td><td>${Math.round(b.y1)}</td><td>${Math.round(b.x2)}</td><td>${Math.round(b.y2)}</td></tr>`).join("");
  $("detailsBox").hidden = boxes.length === 0;
}

async function useFile(file) {
  if (!file || !file.type.startsWith("image/")) { setStatus("Please choose a JPG or PNG image."); return; }
  try {
    image = await createImageBitmap(file);
  } catch { setStatus("This image couldn't be opened. Try a JPG or PNG."); return; }
  if (!session) { setStatus("Still loading the model, your image will run as soon as it's ready."); await modelReady; }
  await runModel();
}

$("file").addEventListener("change", e => useFile(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => useFile(e.dataTransfer.files[0]));

for (const id of ["conf", "iou"]) {
  $(id).addEventListener("input", () => { $(id + "Out").textContent = Number($(id).value).toFixed(2); render(); });
}
$("classes").addEventListener("change", render);
$("showLabels").addEventListener("change", render);
$("showConf").addEventListener("change", render);

$("csv").addEventListener("click", () => {
  const rows = [["cell_type", "confidence", "x1", "y1", "x2", "y2"],
    ...boxes.map(b => [CLASS_NAMES[b.cls], b.score.toFixed(3), ...[b.x1, b.y1, b.x2, b.y2].map(Math.round)])];
  const url = URL.createObjectURL(new Blob([rows.map(r => r.join(",")).join("\n")], { type: "text/csv" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: "detections.csv" });
  a.click(); URL.revokeObjectURL(url);
});

$("canvas").classList.add("empty");
const modelReady = loadModel().catch(err => { setStatus(`The model couldn't load: ${err.message}. Try reloading the page.`); throw err; });
