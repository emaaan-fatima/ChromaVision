# ChromaVision

Colour black-and-white photos with three classic machine learning models: an **ID3 decision tree**, **Gaussian Naive Bayes** and an **RBF SVM**. The models are trained on a 40,000-image subset of COCO 2017 and run entirely in the browser, so no image is uploaded anywhere.

**Live demo:** https://emaaan-fatima-chromavision.static.hf.space/

University project for Introduction to Machine Learning.

## How it works

1. The photo is shrunk to 128 px and converted to Lab colour space.
2. For every pixel, 30 features are computed from its lightness: local brightness and contrast (3 to 63 px windows), edges, texture, relative brightness, position, whole-image brightness and 8 Gabor texture filters.
3. A model predicts one of 32 colour classes (learned with k-means from real photos), or blends them in soft mode.
4. The colour map is smoothed and placed on the original full-size lightness.

## Models

|Model|Details|
|-|-|
|ID3|Written from scratch. Features cut into 8 quantile bins, multi-way splits chosen by information gain.|
|Naive Bayes|Gaussian NB on standardized features, with optional PCA to reduce feature correlation.|
|SVM|RBF kernel approximated with 1024 random Fourier features, then a one-vs-rest linear SVM.|

## Results

Test set results from `evaluate.py` (soft mode, see results/comparison.csv):

|Model|Pixel accuracy|Close colour %|Colour error (ab MAE)|PSNR (dB)|
|-|-|-|-|-|
|ID3|13.2%|57.3%|9.91|22.49|
|Naive Bayes|11.6%|51.3%|11.07|21.51|
|SVM|15.8%|57.3%|9.99|22.18|
|Gray baseline| -|58.1%|10.40|22.32|

## Run the web app locally

The `web/models/` folder must contain `id3.json`, `naive\_bayes.json` and `svm.json`. Then, inside the `web` folder:

```
python -m http.server 8000
```

Open http://localhost:8000. Opening `index.html` directly does not work, because browsers block loading the model files from `file://`. Deployment steps for Hugging Face are in `web/SETUP.md`.

## Dataset

The dataset is not included. Download COCO 2017 images from https://cocodataset.org/#download, put about 40,000 of them in one folder, and set `SOURCE\_FOLDER` in `config.py` to that folder. The scripts only read it; all outputs go into a new `chromavision` folder next to the scripts.

## Training

Install the requirements (Python 3.11):

```
pip install -r requirements.txt
```

Then run these in order:

|Step|Script|Purpose|
|-|-|-|
|1|`dataset\_check.py`|Find corrupt, too small and already black-and-white images|
|2|`duplicate\_check.py`|Remove exact and near duplicates|
|3|`image\_division.py`|Split 70% train, 15% validation, 15% test|
|4|`grayconvert.py`|Make grayscale copies|
|5|`verify\_dataset.py`|Check pairs and that no image is in two splits|
|6|`build\_dataset.py`|Sample pixels, compute features, learn the 32 colours|
|7|`id3.py`, `naive\_bayes.py`, `svm.py`|Train and tune each model on validation|
|8|`evaluate.py`|Compare all models on the test set|

Copy the three `.json` files from `chromavision/models/` into `web/models/` to use them in the web app. To colour a single photo: `python colorize.py photo.jpg svm soft`.

## Limitations

* Colours are muted compared with deep learning colorizers; the models learn general tendencies such as blue sky and green grass.
* The models see only local brightness and texture, not objects, so things that can be any colour (cars, clothes) are guessed.
* Every pixel is one of 32 colours or a blend of them.
* The SVM can take a few seconds per image in the browser.

## Credits

* Built by Eman, supervised by Dr. Mubbashar Saddique.
* Images: [COCO 2017](https://cocodataset.org/) (Lin et al., 2014).
* Sample photos from scikit-image (public domain / CC0).
* Soft colouring uses the annealed-mean idea from Zhang, Isola and Efros, Colorful Image Colorization (2016).

