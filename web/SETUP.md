# ChromaVision web app: how to run it and put it online

The web app is plain HTML, CSS and JavaScript. No npm, no build step, no Python server code.

```
web/
  index.html        the page
  style.css         the look
  js/color.js       Lab colour conversion + image resizing (same numbers as skimage / PIL)
  js/features.js    the 30 pixel features (copy of features.py)
  js/models.js      ID3, Naive Bayes (+ optional PCA) and SVM inference (copy of colorize.py)
  js/pipeline.js    shrink -> features -> model -> colour map -> full size result
  js/app.js         buttons, upload, drawing the results
  samples/          3 sample photos (public domain / CC0, from scikit-image)
  models/           PUT YOUR 3 MODEL FILES HERE
  README.md         settings for Hugging Face (keep the part between the --- lines)
```

## 1. Add your models

Copy these 3 files from `chromavision\models\` (the folder next to your .py files, where id3.py,
naive_bayes.py and svm.py saved them) into `web\models\`:

- `id3.json`
- `naive_bayes.json`
- `svm.json`

## 2. Run it on your computer (VS Code)

The page loads the model files with `fetch`, which browsers block when you just double-click
`index.html`. So open it through a small local server. Either:

**Recommended: Python's built-in server**
1. In VS Code open the `web` folder, then open a terminal (Terminal > New Terminal).
2. Run `python -m http.server 8000`
3. Open `http://localhost:8000` in your browser. Press Ctrl+C in the terminal to stop.
   After changing a file, just refresh the page (Ctrl+F5 if it still shows the old version).

(The Live Server extension also works, but it can hang when VS Code has a big folder open,
like the one with the dataset. Open only the small `web` folder if you use it.)

Check: the three labels under the buttons should be green ("ID3: 30 features, 32 colours", ...).
A red label means that model file is missing or misnamed. Then click a sample or drop a photo.
If something looks wrong, press F12 and look at the Console tab for errors.

## 3. Put it online for free (Hugging Face static Space)

Static Spaces are free: Hugging Face just serves the files, and all the computing happens in
the visitor's browser, so no paid hardware is needed.

1. Make a free account at https://huggingface.co and log in.
2. Click your profile picture > "New Space" (or go to https://huggingface.co/new-space).
3. Fill in: Space name `ChromaVision`, a license (e.g. MIT), Space SDK: **Static**,
   template: **Blank**, visibility Public (or Private while testing). Click "Create Space".
4. On the Space page open the **Files** tab > "Add file" > "Upload files".
5. Drag in everything from the `web` folder, keeping the folders:
   `index.html`, `style.css`, `README.md`, `SETUP.md`, the `js` folder, the `samples` folder and
   the `models` folder (with your 3 .json files). Dragging the folders themselves keeps the structure.
   Uploading `README.md` replaces the automatic one; that's fine, it already has `sdk: static`.
6. Click "Commit changes to main". After a few seconds the **App** tab shows the page, at
   `https://huggingface.co/spaces/<your-username>/ChromaVision`.
7. To update later (for example new models), upload the changed files again the same way.

## If something doesn't work

| what you see | why | fix |
|---|---|---|
| "No models found" when opening index.html by double-click | browsers block `fetch` from `file://` | run `python -m http.server 8000` in the web folder and open http://localhost:8000 |
| a red label for one model | file missing or named differently | file names must be exactly `id3.json`, `naive_bayes.json`, `svm.json` in `models/` |
| "Model expects N features but the app built M" | the model was saved with a feature set the app doesn't know | send the model file to Claude; the app reads `feature_spec` from each file |
| SVM takes a few seconds | 1024 random features x 30 features per pixel | normal; ID3 and Naive Bayes are faster |
