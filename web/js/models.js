// models.js
// Loads the three model files (models/id3.json, naive_bayes.json, svm.json) and colours images.
// Same steps as colorize.py:
//   1. every pixel gets a score for each colour class (model_scores)
//   2. hard mode: best class -> its palette colour
//      soft mode: softmax(scores / T), sharpen with power 1/A, blend the palette colours
//   3. blur the colour map with a small box (meta.smooth_ab_box)

const ChromaModels = (() => {
  // Turn the loaded JSON into fast typed arrays once, so colouring is quick.
  function prepare(model) {
    const K = model.palette.length;
    model._K = K;
    model._palette = model.palette;
    if (model.scaler) {
      model._mean = Float64Array.from(model.scaler.mean);
      model._scale = Float64Array.from(model.scaler.scale);
    }
    if (model.model === "id3") {
      // nodes: leaf = [class, probabilities] (old files: [class]), internal = [feature, edges, kids]
      model._logits = model.tree.map((node) => {
        if (node.length === 3) return null;
        const probs = node[1];
        const row = new Float64Array(K);
        if (probs) for (let c = 0; c < K; c++) row[c] = Math.log(probs[c] + 1e-3);
        else row[node[0]] = 1; // old file without probabilities: only the winning class
        return row;
      });
    } else if (model.model === "naive_bayes") {
      const nb = model.nb;
      model._nbMean = nb.mean.map((r) => Float64Array.from(r));
      model._nbInvVar = nb.var.map((r) => Float64Array.from(r, (v) => 1 / v));
      // the part of the log probability that does not depend on the pixel
      model._nbConst = nb.var.map((r, c) => nb.log_prior[c] - 0.5 * r.reduce((s, v) => s + Math.log(2 * Math.PI * v), 0));
      if (model.pca) {
        model._pcaMean = Float64Array.from(model.pca.mean);
        model._pcaRows = model.pca.components.map((r) => Float64Array.from(r));
      }
    } else if (model.model === "svm") {
      const svm = model.svm;
      model._coef = svm.coef.map((r) => Float64Array.from(r));
      model._intercept = Float64Array.from(svm.intercept);
      if (svm.rff) {
        const F = svm.rff.W.length, D = svm.rff.W[0].length;
        model._D = D;
        model._W = new Float64Array(F * D); // W[f][d] stored as one flat array
        svm.rff.W.forEach((row, f) => model._W.set(row, f * D));
        model._b = Float64Array.from(svm.rff.b);
      }
    } else {
      throw new Error("Unknown model type: " + model.model);
    }
    return model;
  }

  async function load(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);
    return prepare(await response.json());
  }

  // X: features (n rows x F). Returns scores (n rows x K), higher = more likely.
  function scores(model, X, n, F) {
    const K = model._K;
    const out = new Float64Array(n * K);
    const x = new Float64Array(F); // one pixel's (scaled) features

    if (model.model === "id3") {
      const tree = model.tree;
      for (let i = 0; i < n; i++) {
        let node = 0;
        while (tree[node].length === 3) {
          const [feature, edges, kids] = tree[node];
          const value = X[i * F + feature];
          let branch = 0;                    // branch = how many edges are smaller than the value
          while (branch < edges.length && edges[branch] < value) branch++;
          node = kids[branch];
        }
        out.set(model._logits[node], i * K);
      }
      return out;
    }

    const D = model._D;
    const z = D ? new Float64Array(D) : null;
    const rotated = model._pcaRows ? new Float64Array(F) : null;
    for (let i = 0; i < n; i++) {
      for (let f = 0; f < F; f++) x[f] = (X[i * F + f] - model._mean[f]) / model._scale[f];

      if (model.model === "naive_bayes") {
        let v = x;
        if (rotated) { // optional PCA: (x - pca.mean) @ components^T
          for (let r = 0; r < F; r++) {
            let s = 0;
            const row = model._pcaRows[r];
            for (let f = 0; f < F; f++) s += (x[f] - model._pcaMean[f]) * row[f];
            rotated[r] = s;
          }
          v = rotated;
        }
        for (let c = 0; c < K; c++) {
          const m = model._nbMean[c], iv = model._nbInvVar[c];
          let s = 0;
          for (let f = 0; f < F; f++) { const d = v[f] - m[f]; s += d * d * iv[f]; }
          out[i * K + c] = model._nbConst[c] - 0.5 * s;
        }
      } else { // svm
        let feats = x;
        if (z) { // random Fourier features: sqrt(2/D) * cos(x W + b)
          z.set(model._b);
          for (let f = 0; f < F; f++) {
            const xf = x[f], base = f * D;
            for (let d = 0; d < D; d++) z[d] += xf * model._W[base + d];
          }
          const norm = Math.sqrt(2 / D);
          for (let d = 0; d < D; d++) z[d] = norm * Math.cos(z[d]);
          feats = z;
        }
        for (let c = 0; c < K; c++) {
          const w = model._coef[c];
          let s = model._intercept[c];
          for (let d = 0; d < feats.length; d++) s += w[d] * feats[d];
          out[i * K + c] = s;
        }
      }
    }
    return out;
  }

  // Colour map (a, b) for the small image. mode = "soft" or "hard".
  function predictAB(model, X, n, F, w, h, mode) {
    const K = model._K, pal = model._palette;
    const S = scores(model, X, n, F);
    const A = new Float64Array(n), B = new Float64Array(n);
    const T = (model.soft && model.soft.T) || 1, anneal = (model.soft && model.soft.A) || 1;
    const p = new Float64Array(K);
    for (let i = 0; i < n; i++) {
      const row = i * K;
      let best = 0;
      for (let c = 1; c < K; c++) if (S[row + c] > S[row + best]) best = c;
      if (mode === "hard") {
        A[i] = pal[best][0];
        B[i] = pal[best][1];
        continue;
      }
      // softmax with temperature T, then the "annealed mean" (power 1/A) of the palette
      const top = S[row + best] / T;
      let total = 0;
      for (let c = 0; c < K; c++) { p[c] = Math.exp(S[row + c] / T - top); total += p[c]; }
      let wsum = 0, a = 0, b = 0;
      for (let c = 0; c < K; c++) {
        const wc = Math.pow(Math.max(p[c] / total, 1e-12), 1 / anneal);
        wsum += wc; a += wc * pal[c][0]; b += wc * pal[c][1];
      }
      A[i] = a / wsum;
      B[i] = b / wsum;
    }
    const k = (model.meta && model.meta.smooth_ab_box) || 0;
    if (k) return { a: ChromaFeatures.boxMean(A, w, h, k), b: ChromaFeatures.boxMean(B, w, h, k) };
    return { a: A, b: B };
  }

  return { load, prepare, scores, predictAB };
})();

if (typeof module !== "undefined") module.exports = ChromaModels;
