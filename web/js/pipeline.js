// pipeline.js
// The full colouring of one image, same as colorize_image() in colorize.py:
//   full size RGB -> shrink to 128 px -> L -> features -> model -> colour map (a,b)
//   -> enlarge colour map to full size -> combine with the ORIGINAL full size L -> RGB

const ChromaPipeline = (() => {
  // Python's round() rounds halves to the even number (2.5 -> 2), so we do the same
  function pyRound(v) {
    const r = Math.round(v);
    return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
  }

  // rgb: bytes, 3 per pixel. Prepares everything that does not depend on the model.
  function prepareImage(rgb, w, h, workSize) {
    const scale = workSize / Math.max(w, h);
    const sw = Math.max(1, pyRound(w * scale)), sh = Math.max(1, pyRound(h * scale));
    const small = ChromaColor.resizeRGB(rgb, w, h, sw, sh);
    const smallLab = ChromaColor.rgbToLab(small, sw * sh);
    const fullLab = ChromaColor.rgbToLab(rgb, w * h);
    // how colourful the upload is (average chroma); a gray photo gives about 0
    let chroma = 0;
    for (let i = 0; i < sw * sh; i++) chroma += Math.hypot(smallLab.a[i], smallLab.b[i]);
    return { w, h, sw, sh, smallL: smallLab.L, fullL: fullLab.L, chroma: chroma / (sw * sh), featureCache: {} };
  }

  // features depend only on the image and the feature_spec, so they are shared by models
  function featuresFor(prepared, spec) {
    const key = JSON.stringify(spec || null);
    if (!prepared.featureCache[key])
      prepared.featureCache[key] = ChromaFeatures.compute(prepared.smallL, prepared.sw, prepared.sh, spec);
    return prepared.featureCache[key];
  }

  // Returns RGBA bytes of the coloured full size image
  function colorize(prepared, model, mode) {
    const { w, h, sw, sh } = prepared;
    const { X, F } = featuresFor(prepared, model.feature_spec);
    if (model.features && model.features.length !== F)
      throw new Error(`Model expects ${model.features.length} features but the app built ${F}`);
    const ab = ChromaModels.predictAB(model, X, sw * sh, F, sw, sh, mode);
    // the colour map is float32 in Python before it is enlarged
    const a32 = Float64Array.from(ab.a, Math.fround), b32 = Float64Array.from(ab.b, Math.fround);
    const aFull = ChromaColor.resizePlane(a32, sw, sh, w, h);
    const bFull = ChromaColor.resizePlane(b32, sw, sh, w, h);
    return ChromaColor.labToRgba(prepared.fullL, aFull, bFull, w * h);
  }

  // RGBA of the lightness only (what the models "see"), for the grayscale panel
  function grayRgba(prepared) {
    const n = prepared.w * prepared.h;
    return ChromaColor.labToRgba(prepared.fullL, new Float64Array(n), new Float64Array(n), n);
  }

  return { prepareImage, colorize, grayRgba, pyRound };
})();

if (typeof module !== "undefined") module.exports = ChromaPipeline;
