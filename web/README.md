---
title: ChromaVision
emoji: 🎨
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
pinned: false
short_description: Colour grayscale photos with ID3, Naive Bayes and SVM
---

# ChromaVision

Colour a black and white photo with three classic machine learning models (ID3 decision tree,
Gaussian Naive Bayes, and an RBF SVM approximated with random Fourier features), trained on a
40,000 image subset of COCO 2017. Everything runs in the browser in plain JavaScript; no image is uploaded.

How it works: the photo is shrunk to 128 px, 30 numbers are computed for every pixel from its
lightness (local brightness and contrast, edges, texture, Gabor filters, position), each model picks
one of 32 colour classes (or blends them in soft mode), and the colour is put back on the original
full size lightness.
