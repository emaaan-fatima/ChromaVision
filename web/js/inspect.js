
const ChromaInspect = (() => {
  const SWATCH_L = 65;      
  const TOP = 3;            
  const LAST_TESTS = 3;     
  const SHORT = { id3: "ID3", naive_bayes: "NB", svm: "SVM" };   

  let state = null;         
  let last = null;          
  let pending = null;       

  const $ = (id) => document.getElementById(id);

  // ---------- small helpers ----------
  // Lab -> CSS colour string, using color.js (same conversion as the pictures)
  function labCss(L, a, b) {
    const px = ChromaColor.labToRgba([L], [a], [b], 1);
    return `rgb(${px[0]}, ${px[1]}, ${px[2]})`;
  }

  // a friendlier name for each feature (unknown names are shown as they are)
  function niceFeature(name) {
    let m;
    if (name === "L") return "lightness";
    if ((m = name.match(/^mean(\d+)$/))) return `avg. light (${m[1]} px)`;
    if ((m = name.match(/^std(\d+)$/))) return `contrast (${m[1]} px)`;
    if ((m = name.match(/^gmean(\d+)$/))) return `edge density (${m[1]} px)`;
    if ((m = name.match(/^rel(\d+)$/))) return `brighter than area (${m[1]} px)`;
    const fixed = { gx: "edge left/right", gy: "edge up/down", gmag: "edge strength", y: "height in photo",
      x: "left/right position", gmeanL: "photo brightness", gstdL: "photo contrast" };
    return fixed[name] || name;
  }

  // a rough name for a colour class, from its (a, b) values only:
  //   chroma = how colourful (distance from gray), hue = which direction (angle in degrees)
  // Works for any palette, so it also fits models trained later.
  function colourName(a, b) {
    const chroma = Math.hypot(a, b);
    const hue = (Math.atan2(b, a) * 180 / Math.PI + 360) % 360;
    if (chroma < 7) return "gray";
    if (hue >= 25 && hue < 80 && chroma < 32) return "skin / tan";
    let name;
    if (hue >= 345 || hue < 25) name = "pink";
    else if (hue < 48) name = "red";
    else if (hue < 72) name = "orange";
    else if (hue < 100) name = "yellow";
    else if (hue < 125) name = "olive / lime";
    else if (hue < 175) name = "green";
    else if (hue < 225) name = "teal";
    else if (hue < 300) name = chroma < 45 ? "sky blue" : "blue";
    else if (hue < 320) name = "purple";
    else name = "magenta";
    if (chroma < 20) return "grayish " + name;
    if (chroma >= 70) return "bright " + name;
    return name;
  }
 
  const num = (v) => (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3));
 
  // ---------- the "thinking" of one model at one small pixel ----------
  function explain(model, prepared, sx, sy) {
    const key = JSON.stringify(model.feature_spec || null);   // same key pipeline.js uses
    const cached = prepared.featureCache[key];
    if (!cached) return null;
    const { X, F } = cached;
    const i = sy * prepared.sw + sx;
    const row = X.subarray(i * F, (i + 1) * F);              // this pixel's features only
 
    // 1) scores for all classes (the exact same code that coloured the picture)
    const S = ChromaModels.scores(model, row, 1, F);
    const K = model._K;
    const T = (model.soft && model.soft.T) || 1;
 
    // 2) softmax(scores / T) -> probabilities that add up to 1
    let best = 0;
    for (let c = 1; c < K; c++) if (S[c] > S[best]) best = c;
    const p = new Float64Array(K);
    let total = 0;
    for (let c = 0; c < K; c++) { p[c] = Math.exp((S[c] - S[best]) / T); total += p[c]; }
    for (let c = 0; c < K; c++) p[c] /= total;
 
    // 3) top classes (sort the class numbers by probability)
    const order = Array.from({ length: K }, (_, c) => c).sort((a, b) => p[b] - p[a]);
    // (sort keeps equal ones in class order, so the first one is the hard mode winner)
    const top = order.slice(0, TOP).map((c) => ({ cls: c, p: p[c] }));
 
    // 4) ID3 only: walk down the tree again and remember every question on the way
    let path = null;
    if (model.model === "id3") {
      path = [];
      let node = 0;
      while (model.tree[node].length === 3) {
        const [feature, edges, kids] = model.tree[node];
        const value = row[feature];
        let branch = 0;
        while (branch < edges.length && edges[branch] < value) branch++;
        path.push({ feature: model.features[feature], value,
          lo: branch > 0 ? edges[branch - 1] : null, hi: branch < edges.length ? edges[branch] : null });
        node = kids[branch];
      }
    }
    return { top, path };
  }
 
  // one ID3 question as text, e.g. "contrast (7 px) 0.031 ≤ 0.040"
  function testText(t) {
    const name = `<b title="${t.feature}">${niceFeature(t.feature)}</b>`;
    if (t.lo === null) return `${name} ${num(t.value)} &le; ${num(t.hi)}`;
    if (t.hi === null) return `${name} ${num(t.value)} &gt; ${num(t.lo)}`;
    return `${name} ${num(t.lo)} &lt; ${num(t.value)} &le; ${num(t.hi)}`;
  }
 
  // ---------- drawing the panel ----------
  function render(x, y) {
    if (!state) return;
    const { prepared, models, names, outputs, labels } = state;
    const { w, h, sw, sh } = prepared;
    x = Math.min(w - 1, Math.max(0, x));
    y = Math.min(h - 1, Math.max(0, y));
    last = { x, y };
    // full size pixel -> small 128 px pixel (the model works there)
    const sx = Math.min(sw - 1, Math.floor(((x + 0.5) * sw) / w));
    const sy = Math.min(sh - 1, Math.floor(((y + 0.5) * sh) / h));
    const L = prepared.smallL[sy * sw + sx];

    // where the marker sits on the big picture (in % so it works at any size)
    const marker = $("peekMarker");
    marker.hidden = false;
    marker.style.left = ((x + 0.5) / w) * 100 + "%";
    marker.style.top = ((y + 0.5) / h) * 100 + "%";

    $("peekPixel").innerHTML = `<span class="peek-dot" style="background:${labCss(L, 0, 0)}"></span>
      Pixel <b>(${x}, ${y})</b> of ${w} &times; ${h} &middot; model pixel <b>(${sx}, ${sy})</b> of ${sw} &times; ${sh}
      &middot; lightness <b>${L.toFixed(1)}</b>`;

    const cards = [];
    const picks = {};   // class number -> short names of the models whose top guess it is
    for (const name of names) {
      const out = outputs[name];
      if (!out || !out.rgba) continue;               // this model has not finished yet
      const model = models[name];
      const info = explain(model, prepared, sx, sy);
      if (!info) continue;
      const k = 4 * (y * w + x);
      const painted = `rgb(${out.rgba[k]}, ${out.rgba[k + 1]}, ${out.rgba[k + 2]})`;
      const pal = model._palette;
      const best = info.top[0];
      (picks[best.cls] = picks[best.cls] || []).push(SHORT[name] || name);
 
      const rows = info.top.map((t) => `<li>
          <span class="peek-sw" style="background:${labCss(SWATCH_L, pal[t.cls][0], pal[t.cls][1])}"></span>
          <span class="peek-cls"><b>${t.cls}</b> ${colourName(pal[t.cls][0], pal[t.cls][1])}</span>
          <span class="peek-bar"><span style="width:${(t.p * 100).toFixed(1)}%"></span></span>
          <span class="peek-pct">${(t.p * 100).toFixed(1)}%</span></li>`).join("");
 
      let tree = "";
      if (info.path) {
        const depth = info.path.length;
        const maxDepth = (model.meta && model.meta.depth) || depth;
        const tests = info.path.slice(-LAST_TESTS).map((t) => `<li>${testText(t)}</li>`).join("");
        tree = `<div class="peek-tree"><span class="small-label">Decision path: leaf at depth <b>${depth}</b>
          (max ${maxDepth}). Last ${Math.min(LAST_TESTS, depth)} questions:</span><ol start="${Math.max(1, depth - LAST_TESTS + 1)}">${tests}</ol></div>`;
      }
 
      cards.push(`<article class="peek-card">
        <header><b>${labels[name]}</b>
          <span class="peek-painted" title="colour actually painted at this pixel">painted
            <span class="peek-sw" style="background:${painted}"></span></span></header>
        <div class="peek-best">
          <span class="peek-big" style="background:${labCss(SWATCH_L, pal[best.cls][0], pal[best.cls][1])}"></span>
          <span><span class="small-label">Top guess</span><br><b>class ${best.cls}, ${colourName(pal[best.cls][0], pal[best.cls][1])}</b><br>${(best.p * 100).toFixed(1)}% sure</span>
        </div>
        <ol class="peek-top">${rows}</ol>
        ${tree}
      </article>`);
    }
    // palette strip: ring + model name under every class that some model picked here
    document.querySelectorAll("#peekPalette .peek-class").forEach((el) => {
      const who = picks[el.dataset.cls];
      el.classList.toggle("picked", !!who);
      el.querySelector(".peek-who").textContent = who ? who.join(" ") : "";
    });
 
    $("peekModels").innerHTML = cards.join("") || `<p class="hint">Waiting for the models to finish...</p>`;
  }
 
  // pointer -> picture pixel. Several events can come per frame, so only the newest is drawn.
  function pointAt(canvas, event) {
    if (!state) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const { w, h } = state.prepared;
    pending = { x: Math.floor(((event.clientX - rect.left) / rect.width) * w),
                y: Math.floor(((event.clientY - rect.top) / rect.height) * h) };
    requestAnimationFrame(() => {
      if (pending) { render(pending.x, pending.y); pending = null; }
    });
  }
 
  // ---------- called by app.js ----------
  // a new run starts: remember what to inspect, show the panel
  function start(newState) {
    state = newState;
    $("peek").hidden = false;
    $("peekModels").innerHTML = `<p class="hint">Waiting for the models to finish...</p>`;
    $("peekPixel").textContent = "";
    $("peekMarker").hidden = true;
    last = null;
    drawPalette();
  }
 
  // all colour classes of the palette in one strip (the models share one palette)
  function drawPalette() {
    const first = state.names.map((n) => state.models[n]).find((m) => m);
    if (!first) return;
    $("peekPalette").innerHTML = first._palette.map(([a, b], c) => {
      const name = colourName(a, b);
      return `<span class="peek-class" data-cls="${c}" title="class ${c}: ${name}">
        <span class="peek-chip" style="background:${labCss(SWATCH_L, a, b)}">${c}</span><span class="peek-who"></span></span>`;
    }).join("");
  }
 
  // a model finished: refresh the panel (at the centre of the photo if nothing is picked yet)
  function refresh() {
    if (!state) return;
    if (last) render(last.x, last.y);
    else render(Math.floor(state.prepared.w / 2), Math.floor(state.prepared.h / 2));
  }
 
  // hover / touch on the big before-after picture and on every result card
  function setup() {
    const compare = $("compare");
    const onStage = (e) => pointAt($("stageColour"), e);
    compare.addEventListener("pointermove", onStage);
    compare.addEventListener("pointerdown", onStage);
    const onCard = (e) => {
      const canvas = e.target.closest(".result") && e.target.closest(".result").querySelector("canvas");
      if (canvas && e.target === canvas) pointAt(canvas, e);
    };
    $("results").addEventListener("pointermove", onCard);
    $("results").addEventListener("pointerdown", onCard);
  }
 
  return { setup, start, refresh, explain, colourName };
})();
 
if (typeof module !== "undefined") module.exports = ChromaInspect;
 