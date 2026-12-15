// features.js
// Turns the lightness (L) of the small 128 px image into numbers for every pixel.
// This is a line-by-line copy of compute_features() in features.py, so the browser
// gives the models exactly what they saw during training.
// Which features to build is read from the model file ("feature_spec").
// Borders: pixels outside the image copy the nearest edge pixel (scipy mode="nearest").

const ChromaFeatures = (() => {
  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

  // box mean of size k (scipy.ndimage.uniform_filter): rows first, then columns
  function boxMean(src, w, h, k) {
    const before = Math.floor(k / 2), after = k - before - 1;
    const tmp = new Float64Array(w * h), out = new Float64Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let d = -before; d <= after; d++) s += src[y * w + clamp(x + d, 0, w - 1)];
        tmp[y * w + x] = s / k;
      }
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let d = -before; d <= after; d++) s += tmp[clamp(y + d, 0, h - 1) * w + x];
        out[y * w + x] = s / k;
      }
    return out;
  }

  // correlation with a square kernel (kernel given as rows), edge pixels repeated
  function correlate(src, w, h, kernel) {
    const size = kernel.length, half = Math.floor(size / 2);
    const out = new Float64Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let m = 0; m < size; m++) {
          const row = clamp(y + m - half, 0, h - 1) * w;
          const kr = kernel[m];
          for (let n = 0; n < size; n++) s += kr[n] * src[row + clamp(x + n - half, 0, w - 1)];
        }
        out[y * w + x] = s;
      }
    return out;
  }

  // Gabor kernels: same formula as gabor_kernels() in features.py
  function gaborKernels(frequency, angleNumber, angles) {
    const theta = (Math.PI * angleNumber) / angles;
    const sigma = 0.56 / frequency;
    const half = Math.ceil(3 * sigma);
    const size = 2 * half + 1;
    const gauss = [], real = [], imag = [];
    let gsum = 0;
    for (let i = 0; i < size; i++) {
      gauss.push(new Float64Array(size));
      for (let j = 0; j < size; j++) {
        const y = i - half, x = j - half;
        gauss[i][j] = Math.exp(-(x * x + y * y) / (2 * sigma * sigma));
        gsum += gauss[i][j];
      }
    }
    let rsum = 0;
    for (let i = 0; i < size; i++) {
      real.push(new Float64Array(size));
      imag.push(new Float64Array(size));
      for (let j = 0; j < size; j++) {
        const y = i - half, x = j - half;
        gauss[i][j] /= gsum;
        const along = x * Math.cos(theta) + y * Math.sin(theta);
        real[i][j] = gauss[i][j] * Math.cos(2 * Math.PI * frequency * along);
        imag[i][j] = gauss[i][j] * Math.sin(2 * Math.PI * frequency * along);
        rsum += real[i][j];
      }
    }
    // remove the "average brightness" part of the real kernel
    for (let i = 0; i < size; i++) for (let j = 0; j < size; j++) real[i][j] -= gauss[i][j] * rsum;
    return { real, imag };
  }

  // L: Float64Array (0..100) of a w x h image. spec: model["feature_spec"].
  // Returns { X: Float64Array(n * F), F } with one row of F features per pixel.
  function compute(L, w, h, spec) {
    // old (v1) model files have no feature_spec: they used these settings
    spec = spec || { windows: [3, 7, 15], grad_windows: [], rel_windows: [], position: true, global: false };
    const n = w * h;
    const g = new Float64Array(n);
    for (let i = 0; i < n; i++) g[i] = L[i] / 100;

    const maps = [g];
    const means = {};
    for (const k of spec.windows) {
      const mean = boxMean(g, w, h, k);
      const sq = new Float64Array(n);
      for (let i = 0; i < n; i++) sq[i] = g[i] * g[i];
      const meanSq = boxMean(sq, w, h, k);
      const std = new Float64Array(n);
      for (let i = 0; i < n; i++) std[i] = Math.sqrt(Math.max(meanSq[i] - mean[i] * mean[i], 0));
      means[k] = mean;
      maps.push(mean, std);
    }

    // Sobel edges. scipy's convolve() flips the kernel, so as a correlation the kernel is mirrored.
    const sobelX = [[1, 0, -1], [2, 0, -2], [1, 0, -1]].map((r) => r.map((v) => v / 8));
    const sobelY = [[1, 2, 1], [0, 0, 0], [-1, -2, -1]].map((r) => r.map((v) => v / 8));
    const gx = correlate(g, w, h, sobelX), gy = correlate(g, w, h, sobelY);
    const edge = new Float64Array(n);
    for (let i = 0; i < n; i++) edge[i] = Math.sqrt(gx[i] * gx[i] + gy[i] * gy[i]);
    maps.push(gx, gy, edge);

    for (const k of spec.grad_windows || []) maps.push(boxMean(edge, w, h, k)); // texture
    for (const k of spec.rel_windows || []) {                                   // relative brightness
      const m = means[k] || boxMean(g, w, h, k);
      const rel = new Float64Array(n);
      for (let i = 0; i < n; i++) rel[i] = g[i] - m[i];
      maps.push(rel);
    }

    if (spec.position) {
      const ys = new Float64Array(n), xs = new Float64Array(n);
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          ys[y * w + x] = y / Math.max(h - 1, 1);
          xs[y * w + x] = x / Math.max(w - 1, 1);
        }
      maps.push(ys, xs);
    }

    if (spec.global) { // whole image brightness: mean and (population) std of L
      let s = 0;
      for (let i = 0; i < n; i++) s += g[i];
      const mean = s / n;
      let v = 0;
      for (let i = 0; i < n; i++) v += (g[i] - mean) ** 2;
      maps.push(new Float64Array(n).fill(mean), new Float64Array(n).fill(Math.sqrt(v / n)));
    }

    if (spec.gabor) { // texture direction / size detectors
      const { frequencies, angles, window } = spec.gabor;
      for (const freq of frequencies)
        for (let a = 0; a < angles; a++) {
          const { real, imag } = gaborKernels(freq, a, angles);
          const r = correlate(g, w, h, real), im = correlate(g, w, h, imag);
          const energy = new Float64Array(n);
          for (let i = 0; i < n; i++) energy[i] = Math.sqrt(r[i] * r[i] + im[i] * im[i]);
          maps.push(boxMean(energy, w, h, window));
        }
    }

    // put the maps side by side: row i = all features of pixel i
    const F = maps.length;
    const X = new Float64Array(n * F);
    for (let f = 0; f < F; f++) {
      const m = maps[f];
      for (let i = 0; i < n; i++) X[i * F + f] = Math.fround(m[i]); // float32, like Python
    }
    return { X, F };
  }

  return { compute, boxMean };
})();

if (typeof module !== "undefined") module.exports = ChromaFeatures;
