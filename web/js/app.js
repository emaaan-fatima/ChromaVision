// // app.js
// // The page itself: loads the models, reads the chosen image, runs the models and shows the results.

// const MODEL_NAMES = { id3: "ID3", naive_bayes: "Naive Bayes", svm: "SVM" };
// const MAX_SIDE = 1024;          // very large photos are shrunk to this first, to keep the page fast
// const COLOUR_THRESHOLD = 5;     // average chroma above this = the upload is a colour photo

// const models = {};              // name -> loaded model (only the ones that loaded)
// let prepared = null;            // the current image, ready for colouring
// let originalCanvas = null;      // the upload as it is (shown when it was a colour photo)
// let choice = "all";             // "all" or one model name
// let mode = "soft";              // "soft" or "hard"
// let runId = 0;                  // lets a new run cancel an old one that is still going

// const $ = (id) => document.getElementById(id);
// const nextFrame = () => new Promise((r) => setTimeout(r, 0)); // let the browser repaint

// function setStatus(text, isError = false) {
//   $("status").textContent = text;
//   $("status").classList.toggle("error", isError);
// }

// // ---------- 1. load the three model files from models/ ----------
// async function loadModels() {
//   const chips = [];
//   for (const name of Object.keys(MODEL_NAMES)) {
//     try {
//       models[name] = await ChromaModels.load(`models/${name}.json`);
//       const m = models[name];
//       chips.push(`<span class="chip ok">${MODEL_NAMES[name]}: ${m.features.length} features, ${m.palette.length} colours</span>`);
//     } catch (err) {
//       console.warn(err);
//       chips.push(`<span class="chip bad" title="${err.message}">${MODEL_NAMES[name]}: models/${name}.json not found</span>`);
//     }
//   }
//   $("modelStatus").innerHTML = chips.join("");
//   if (Object.keys(models).length === 0) {
//     setStatus("No models found. Copy id3.json, naive_bayes.json and svm.json into the models folder, "
//       + "and open the page through a local server (see SETUP.md), not by double-clicking index.html.", true);
//   } else {
//     setStatus("Models ready. Choose an image.");
//   }
// }

// // ---------- 2. read an image file or URL into RGB bytes ----------
// function loadImage(src) {
//   return new Promise((resolve, reject) => {
//     const img = new Image();
//     img.onload = () => resolve(img);
//     img.onerror = () => reject(new Error("Could not open that image."));
//     img.src = src;
//   });
// }

// async function useImage(src) {
//   const img = await loadImage(src);
//   // shrink very large photos (keeps the shape)
//   const scale = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
//   const w = Math.max(1, Math.round(img.naturalWidth * scale));
//   const h = Math.max(1, Math.round(img.naturalHeight * scale));
//   originalCanvas = document.createElement("canvas");
//   originalCanvas.width = w;
//   originalCanvas.height = h;
//   const ctx = originalCanvas.getContext("2d", { willReadFrequently: true });
//   ctx.drawImage(img, 0, 0, w, h);
//   const rgba = ctx.getImageData(0, 0, w, h).data;

//   // RGBA -> RGB (transparent parts become white)
//   const rgb = new Uint8Array(w * h * 3);
//   for (let i = 0; i < w * h; i++) {
//     const alpha = rgba[4 * i + 3] / 255;
//     for (let c = 0; c < 3; c++) rgb[3 * i + c] = Math.round(rgba[4 * i + c] * alpha + 255 * (1 - alpha));
//   }
//   const workSize = (Object.values(models)[0] || {}).work_size || 128;
//   prepared = ChromaPipeline.prepareImage(rgb, w, h, workSize);
//   run();
// }

// // ---------- 3. run the chosen model(s) and draw the results ----------
// function makePanel(title, meta) {
//   const fig = document.createElement("figure");
//   fig.className = "card result";
//   fig.innerHTML = `<canvas></canvas><figcaption><span><span class="name">${title}</span>
//     <span class="meta">${meta || ""}</span></span><a hidden>Download</a></figcaption>`;
//   $("results").appendChild(fig);
//   return fig;
// }

// function drawPanel(fig, rgba, w, h, fileName) {
//   const canvas = fig.querySelector("canvas");
//   canvas.width = w;
//   canvas.height = h;
//   canvas.getContext("2d").putImageData(new ImageData(rgba, w, h), 0, 0);
//   const link = fig.querySelector("a");
//   link.hidden = false;
//   link.download = fileName;
//   link.href = canvas.toDataURL("image/png");
// }

// async function run() {
//   if (!prepared) return;
//   const myRun = ++runId;
//   const { w, h } = prepared;
//   const names = (choice === "all" ? Object.keys(MODEL_NAMES) : [choice]).filter((n) => models[n]);
//   if (names.length === 0) { setStatus("That model is not loaded (see the red label above).", true); return; }

//   $("results").innerHTML = "";
//   const isColour = prepared.chroma > COLOUR_THRESHOLD;
//   drawPanel(makePanel("Grayscale input", isColour ? "made from your colour photo" : ""),
//     ChromaPipeline.grayRgba(prepared), w, h, "grayscale.png");

//   // empty panels first, so the layout does not jump while models run
//   const panels = {};
//   for (const name of names) {
//     panels[name] = makePanel(MODEL_NAMES[name], "working...");
//     panels[name].classList.add("pending");
//   }
//   if (isColour) {
//     const fig = makePanel("Original", "real colours");
//     const rgba = originalCanvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, w, h).data;
//     drawPanel(fig, new Uint8ClampedArray(rgba), w, h, "original.png");
//   }

//   for (const name of names) {
//     setStatus(`Colouring with ${MODEL_NAMES[name]}...`);
//     await nextFrame();
//     if (myRun !== runId) return; // the user started something new
//     try {
//       const start = performance.now();
//       const rgba = ChromaPipeline.colorize(prepared, models[name], mode);
//       const ms = Math.round(performance.now() - start);
//       drawPanel(panels[name], rgba, w, h, `chromavision_${name}_${mode}.png`);
//       panels[name].classList.remove("pending");
//       panels[name].querySelector(".meta").textContent = `${mode}, ${ms} ms`;
//     } catch (err) {
//       console.error(err);
//       panels[name].querySelector(".meta").textContent = "error: " + err.message;
//     }
//   }
//   setStatus(`Done: ${w} x ${h} px. ${isColour ? "Your photo had colour, so the original is shown for comparison." : ""}`);
// }

// // ---------- 4. buttons, file picker and drag and drop ----------
// function setupSegmented(id, onChange) {
//   $(id).addEventListener("click", (e) => {
//     const button = e.target.closest("button");
//     if (!button) return;
//     $(id).querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === button));
//     onChange(button.dataset.value);
//   });
// }

// function useFile(file) {
//   if (!file || !file.type.startsWith("image/")) { setStatus("Please choose an image file.", true); return; }
//   const url = URL.createObjectURL(file);
//   useImage(url).catch((err) => setStatus(err.message, true));
// }

// setupSegmented("modelChoice", (v) => { choice = v; run(); });
// setupSegmented("modeChoice", (v) => { mode = v; run(); });
// $("fileInput").addEventListener("change", (e) => useFile(e.target.files[0]));
// document.querySelectorAll(".sample").forEach((b) =>
//   b.addEventListener("click", () => useImage(b.dataset.src).catch((err) => setStatus(err.message, true))));

// const drop = $("dropZone");
// drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragging"); });
// drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
// drop.addEventListener("drop", (e) => {
//   e.preventDefault();
//   drop.classList.remove("dragging");
//   useFile(e.dataTransfer.files[0]);
// });

// loadModels();
// app.js
// The page itself: loads the models, reads the chosen image, runs the models and shows the results.
 
const MODEL_NAMES = { id3: "ID3", naive_bayes: "Naive Bayes", svm: "SVM" };
const MAX_SIDE = 1024;          // very large photos are shrunk to this first, to keep the page fast
const COLOUR_THRESHOLD = 5;     // average chroma above this = the upload is a colour photo
 
const models = {};              // name -> loaded model (only the ones that loaded)
let prepared = null;            // the current image, ready for colouring
let originalCanvas = null;      // the upload as it is (shown when it was a colour photo)
let choice = "all";             // "all" or one model name
let mode = "soft";              // "soft" or "hard"
let runId = 0;                  // lets a new run cancel an old one that is still going
let outputs = {};               // key -> { fig, rgba, label } for every picture on the page
let selected = null;            // which output is shown on the big before/after slider
 
const $ = (id) => document.getElementById(id);
const nextFrame = () => new Promise((r) => setTimeout(r, 0)); // let the browser repaint
 
function setStatus(text, isError = false, isBusy = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
  $("status").classList.toggle("busy", isBusy);
}
 
// ---------- 1. load the three model files from models/ ----------
async function loadModels() {
  const chips = [];
  for (const name of Object.keys(MODEL_NAMES)) {
    try {
      models[name] = await ChromaModels.load(`models/${name}.json`);
      const m = models[name];
      chips.push(`<span class="chip ok">${MODEL_NAMES[name]}: ${m.features.length} features, ${m.palette.length} colours</span>`);
    } catch (err) {
      console.warn(err);
      chips.push(`<span class="chip bad" title="${err.message}">${MODEL_NAMES[name]}: models/${name}.json not found</span>`);
    }
  }
  $("modelStatus").innerHTML = chips.join("");
  if (Object.keys(models).length === 0) {
    setStatus("No models found. Copy id3.json, naive_bayes.json and svm.json into the models folder, "
      + "and open the page through a local server (see SETUP.md), not by double-clicking index.html.", true);
  } else {
    setStatus("Models ready. Choose an image.");
  }
}
 
// ---------- 2. read an image file or URL into RGB bytes ----------
function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not open that image."));
    img.src = src;
  });
}
 
async function useImage(src) {
  const img = await loadImage(src);
  // shrink very large photos (keeps the shape)
  const scale = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.max(1, Math.round(img.naturalWidth * scale));
  const h = Math.max(1, Math.round(img.naturalHeight * scale));
  originalCanvas = document.createElement("canvas");
  originalCanvas.width = w;
  originalCanvas.height = h;
  const ctx = originalCanvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
 
  // RGBA -> RGB (transparent parts become white)
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0; i < w * h; i++) {
    const alpha = rgba[4 * i + 3] / 255;
    for (let c = 0; c < 3; c++) rgb[3 * i + c] = Math.round(rgba[4 * i + c] * alpha + 255 * (1 - alpha));
  }
  const workSize = (Object.values(models)[0] || {}).work_size || 128;
  prepared = ChromaPipeline.prepareImage(rgb, w, h, workSize);
  run();
}
 
// ---------- 3. run the chosen model(s) and draw the results ----------
function makePanel(key, title, meta) {
  const fig = document.createElement("figure");
  fig.className = "result";
  fig.addEventListener("click", (e) => { if (!e.target.closest("a")) select(key); });
  outputs[key] = { fig, rgba: null, label: title };
  fig.innerHTML = `<canvas></canvas><figcaption><span><span class="name">${title}</span>
    <span class="meta">${meta || ""}</span></span><a hidden>Download</a></figcaption>`;
  $("results").appendChild(fig);
  return fig;
}
 
function drawCanvas(canvas, rgba, w, h) {
  canvas.width = w;
  canvas.height = h;
  canvas.getContext("2d").putImageData(new ImageData(rgba, w, h), 0, 0);
}
 
// put one output on the big before/after slider (right side; the left side is always grayscale)
function select(key) {
  const out = outputs[key];
  if (!out || !out.rgba) return;
  selected = key;
  drawCanvas($("stageColour"), out.rgba, prepared.w, prepared.h);
  $("stageLabel").textContent = out.label;
  for (const k in outputs) outputs[k].fig.classList.toggle("selected", k === key);
}
 
function drawPanel(key, rgba, w, h, fileName) {
  const fig = outputs[key].fig;
  outputs[key].rgba = rgba;
  const canvas = fig.querySelector("canvas");
  canvas.width = w;
  canvas.height = h;
  canvas.getContext("2d").putImageData(new ImageData(rgba, w, h), 0, 0);
  const link = fig.querySelector("a");
  link.hidden = false;
  link.download = fileName;
  link.href = canvas.toDataURL("image/png");
}
 
async function run() {
  if (!prepared) return;
  const myRun = ++runId;
  const { w, h } = prepared;
  const names = (choice === "all" ? Object.keys(MODEL_NAMES) : [choice]).filter((n) => models[n]);
  if (names.length === 0) { setStatus("That model is not loaded (see the red label above).", true); return; }
 
  $("results").innerHTML = "";
  outputs = {};
  const firstRun = $("resultsSection").hidden;
  $("resultsSection").hidden = false;
  const isColour = prepared.chroma > COLOUR_THRESHOLD;
  const gray = ChromaPipeline.grayRgba(prepared);
  makePanel("gray", "Grayscale input", isColour ? "from your colour photo" : "what the models see");
  drawPanel("gray", gray, w, h, "grayscale.png");
  drawCanvas($("stageGray"), gray, w, h);
  drawCanvas($("stageColour"), gray, w, h);   // until the first model is done
  $("stageLabel").textContent = "working...";
  if (firstRun) $("resultsSection").scrollIntoView({ behavior: "smooth" });
  const wanted = selected;                      // keep the user's choice when re-running
 
  // empty panels first, so the layout does not jump while models run
  const panels = {};
  for (const name of names) {
    panels[name] = makePanel(name, MODEL_NAMES[name], "waiting...");
    panels[name].classList.add("pending");
  }
  if (isColour) {
    makePanel("original", "Original", "real colours");
    const rgba = originalCanvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, w, h).data;
    drawPanel("original", new Uint8ClampedArray(rgba), w, h, "original.png");
    if (wanted === "original") select("original");
  }
 
  for (const name of names) {
    setStatus(`Colouring with ${MODEL_NAMES[name]}...`, false, true);
    panels[name].querySelector(".meta").textContent = "colouring...";
    await nextFrame();
    if (myRun !== runId) return; // the user started something new
    try {
      const start = performance.now();
      const rgba = ChromaPipeline.colorize(prepared, models[name], mode);
      const ms = Math.round(performance.now() - start);
      drawPanel(name, rgba, w, h, `chromavision_${name}_${mode}.png`);
      // show the first finished model on the slider (or the one the user picked before)
      if (name === wanted || !outputs[selected] || !outputs[selected].rgba || selected === "gray") select(name);
      panels[name].classList.remove("pending");
      panels[name].querySelector(".meta").textContent = `${mode}, ${ms} ms`;
    } catch (err) {
      console.error(err);
      panels[name].querySelector(".meta").textContent = "error: " + err.message;
    }
  }
  setStatus(`Done: ${w} x ${h} px. ${isColour ? "Your photo had colour, so the original is shown for comparison." : ""}`);
}
 
// ---------- 4. buttons, file picker and drag and drop ----------
function setupSegmented(id, onChange) {
  $(id).addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (!button) return;
    $(id).querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === button));
    onChange(button.dataset.value);
  });
}
 
function useFile(file) {
  if (!file || !file.type.startsWith("image/")) { setStatus("Please choose an image file.", true); return; }
  const url = URL.createObjectURL(file);
  useImage(url).catch((err) => setStatus(err.message, true));
}
 
// before/after slider: the gray layer is cut off at the slider position
$("compareSlider").addEventListener("input", (e) => $("compare").style.setProperty("--pos", e.target.value + "%"));
 
setupSegmented("modelChoice", (v) => { choice = v; run(); });
setupSegmented("modeChoice", (v) => { mode = v; run(); });
$("fileInput").addEventListener("change", (e) => useFile(e.target.files[0]));
document.querySelectorAll(".sample").forEach((b) =>
  b.addEventListener("click", () => useImage(b.dataset.src).catch((err) => setStatus(err.message, true))));
 
const drop = $("dropZone");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragging"); });
drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("dragging");
  useFile(e.dataTransfer.files[0]);
});
 
loadModels();
 