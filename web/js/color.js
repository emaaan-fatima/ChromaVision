// color.js
// Colour maths and image resizing, written to give the same numbers as the Python side:
//   rgbToLab / labToRgb  = skimage.color.rgb2lab / lab2rgb  (sRGB, D65 white)
//   resizeRGB / resizePlane = PIL Image.resize(..., Image.BILINEAR)
// Everything here works on plain typed arrays, one number per pixel per channel.

const ChromaColor = (() => {
  // sRGB (linear) -> XYZ matrix and its inverse (same numbers skimage uses)
  const XYZ_FROM_RGB = [
    [0.412453, 0.357580, 0.180423],
    [0.212671, 0.715160, 0.072169],
    [0.019334, 0.119193, 0.950227],
  ];
  const RGB_FROM_XYZ = [
    [3.2404813432005266, -1.5371515162713183, -0.4985363261688878],
    [-0.9692549499965682, 1.8759900014898907, 0.04155592655829284],
    [0.055646639135177166, -0.20404133836651123, 1.0573110696453443],
  ];
  const WHITE = [0.95047, 1.0, 1.08883]; // D65 reference white

  // screen value (0..1) -> linear light
  function toLinear(c) {
    return c > 0.04045 ? Math.pow((c + 0.055) / 1.055, 2.4) : c / 12.92;
  }
  // linear light -> screen value (0..1)
  function fromLinear(c) {
    return c > 0.0031308 ? 1.055 * Math.pow(c, 1 / 2.4) - 0.055 : 12.92 * c;
  }
  function f(t) {
    return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
  }
  function fInv(t) {
    return t > 0.2068966 ? t * t * t : (t - 16 / 116) / 7.787;
  }

  // rgb: Uint8ClampedArray / Uint8Array with 3 values per pixel (r,g,b 0..255)
  // returns {L, a, b}: Float64Arrays, L in 0..100
  function rgbToLab(rgb, n) {
    const L = new Float64Array(n), A = new Float64Array(n), B = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const r = toLinear(rgb[3 * i] / 255), g = toLinear(rgb[3 * i + 1] / 255), b = toLinear(rgb[3 * i + 2] / 255);
      const x = (XYZ_FROM_RGB[0][0] * r + XYZ_FROM_RGB[0][1] * g + XYZ_FROM_RGB[0][2] * b) / WHITE[0];
      const y = (XYZ_FROM_RGB[1][0] * r + XYZ_FROM_RGB[1][1] * g + XYZ_FROM_RGB[1][2] * b) / WHITE[1];
      const z = (XYZ_FROM_RGB[2][0] * r + XYZ_FROM_RGB[2][1] * g + XYZ_FROM_RGB[2][2] * b) / WHITE[2];
      const fx = f(x), fy = f(y), fz = f(z);
      L[i] = 116 * fy - 16;
      A[i] = 500 * (fx - fy);
      B[i] = 200 * (fy - fz);
    }
    return { L, a: A, b: B };
  }

  // L, a, b: Float64Arrays. Returns RGBA bytes ready for a canvas ImageData.
  function labToRgba(L, A, B, n) {
    const out = new Uint8ClampedArray(4 * n);
    for (let i = 0; i < n; i++) {
      const fy = (L[i] + 16) / 116;
      const fx = A[i] / 500 + fy;
      const fz = Math.max(fy - B[i] / 200, 0); // negative Z is clipped, like skimage
      const x = fInv(fx) * WHITE[0], y = fInv(fy) * WHITE[1], z = fInv(fz) * WHITE[2];
      for (let c = 0; c < 3; c++) {
        const lin = RGB_FROM_XYZ[c][0] * x + RGB_FROM_XYZ[c][1] * y + RGB_FROM_XYZ[c][2] * z;
        const v = Math.min(Math.max(fromLinear(Math.max(lin, 0)), 0), 1);
        out[4 * i + c] = Math.floor(v * 255); // Python does (clip(rgb,0,1)*255).astype(uint8)
      }
      out[4 * i + 3] = 255;
    }
    return out;
  }

  // ---------- PIL style bilinear resize ----------
  // For every output position, which input pixels it uses and with what weight.
  // When shrinking, the filter gets wider (that is PIL's built-in antialiasing).
  function resampleWeights(inSize, outSize) {
    const scale = inSize / outSize;
    const filterScale = Math.max(scale, 1);
    const support = filterScale; // bilinear filter support is 1, scaled
    const list = [];
    for (let x = 0; x < outSize; x++) {
      const center = (x + 0.5) * scale;
      const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
      const xmax = Math.min(Math.trunc(center + support + 0.5), inSize);
      const w = [];
      let total = 0;
      for (let j = xmin; j < xmax; j++) {
        const t = Math.abs((j - center + 0.5) / filterScale);
        const wj = t < 1 ? 1 - t : 0;
        w.push(wj);
        total += wj;
      }
      list.push({ start: xmin, w: w.map((v) => (total ? v / total : 0)) });
    }
    return list;
  }

  // Resize a planar image with `channels` numbers per pixel (interleaved).
  // round8 = true: round and clamp to 0..255 after each pass (what PIL does for 8 bit images).
  function resizeInterleaved(src, w, h, channels, newW, newH, round8) {
    const fix = round8 ? (v) => Math.min(255, Math.max(0, Math.round(v))) : (v) => v;
    // pass 1: horizontal
    let tmp = src, tw = w;
    if (newW !== w) {
      const wx = resampleWeights(w, newW);
      tmp = new Float64Array(newW * h * channels);
      for (let y = 0; y < h; y++)
        for (let x = 0; x < newW; x++)
          for (let c = 0; c < channels; c++) {
            let s = 0;
            const { start, w: ws } = wx[x];
            for (let k = 0; k < ws.length; k++) s += ws[k] * src[((y * w) + start + k) * channels + c];
            tmp[(y * newW + x) * channels + c] = fix(s);
          }
      tw = newW;
    }
    // pass 2: vertical
    if (newH === h) return tmp;
    const wy = resampleWeights(h, newH);
    const out = new Float64Array(tw * newH * channels);
    for (let y = 0; y < newH; y++) {
      const { start, w: ws } = wy[y];
      for (let x = 0; x < tw; x++)
        for (let c = 0; c < channels; c++) {
          let s = 0;
          for (let k = 0; k < ws.length; k++) s += ws[k] * tmp[((start + k) * tw + x) * channels + c];
          out[(y * tw + x) * channels + c] = fix(s);
        }
    }
    return out;
  }

  // RGB bytes (3 per pixel) -> resized RGB bytes
  function resizeRGB(rgb, w, h, newW, newH) {
    return resizeInterleaved(rgb, w, h, 3, newW, newH, true);
  }
  // one float plane (like PIL mode "F") -> resized float plane
  function resizePlane(plane, w, h, newW, newH) {
    return resizeInterleaved(plane, w, h, 1, newW, newH, false);
  }

  return { rgbToLab, labToRgba, resizeRGB, resizePlane };
})();

if (typeof module !== "undefined") module.exports = ChromaColor; // lets Node load it for testing
