# ML Multi-Model System

A machine learning project (FCAI) that combines three classic ML tasks in one place, with a **Streamlit** web app to try every model interactively.

| Part | Task | Type | Data |
|------|------|------|------|
| **A** | Car price prediction | Regression | Used-car listings (~4,200 rows) |
| **B** | Flower image classification | Multi-class classification + clustering | Daisy / Rose / Sunflower (2,279 images) |
| **C** | SMS spam detection | Binary text classification | English (5,574 msgs) + Arabic (2,160 msgs) |

---

## Features

- Full ML pipelines: cleaning -> EDA -> preprocessing -> feature extraction -> tuning on a validation set -> final test evaluation.
- Train / validation / test splits, with hyperparameters chosen on the validation set only.
- **Logistic Regression implemented from scratch** (NumPy, one-vs-rest) and compared with scikit-learn.
- **Voting ensemble** (LR + KNN + SVM) for flower images.
- **Arabic and English** text preprocessing (including Arabic stemming).
- A clean **Streamlit GUI** with one tab per task, prediction probabilities, and input summaries.

---

## Project Structure

```
ML_Project_FCAI/
|-- GUI/
|   |-- GUI.py                       # Streamlit app (3 tabs)
|   |-- image_preprocessing.py       # Image pipeline (crop, HSV, HOG, PCA)
|   |-- text_cleaning_english.py     # English text cleaning
|   |-- arabic_text_preprocessing.py # Arabic text cleaning + stemming
|   |-- numerical_preprocessing.py   # Car-feature engineering
|   `-- Backgrounds/                 # UI background images
|-- part_a_numerical/
|   |-- part_a_numerical.ipynb       # Car price regression notebook
|   `-- combined_data_v2.csv
|-- part_b_images/
|   |-- FlowersClassification_Final.ipynb
|   `-- ScratchLogisticRegression.py # Logistic Regression from scratch
|-- part_c_text/
|   |-- SpamNotSpamClassification.ipynb   # English
|   |-- ArabicClassificationModel.ipynb   # Arabic
|   |-- data.csv
|   `-- arabic-sms-dataset-messy.csv
`-- models/                          # Saved trained models used by the GUI
    |-- part_a_numerical/
    |-- part_b_images/
    `-- part_c_text/
```

---

## Part A - Car Price Prediction

**Models:** Linear Regression, KNN Regressor (k=5)

Feature engineering includes vehicle age, log-odometer, title length, luxury-brand flag, and keyword flags (`4x4`, `v8`, `diesel`, `turbo`, `awd`, `hybrid`, etc.) extracted from listing titles. Prices are limited to the range **1,500 – 38,150** to remove extreme outliers.

| Model | MAE | RMSE | R² (test) |
|-------|-----|------|-----------|
| Linear Regression | 4,376.6 | 6,797.4 | 0.440 |
| **KNN Regressor** | **3,810.3** | **5,756.6** | **0.598** |

---

## Part B - Flower Image Classification

**Classes:** `daisy`, `rose`, `sunflower`

**Pipeline:** crop -> resize to 64×64 -> normalization -> HSV color features + HOG features -> flatten -> PCA (98% variance, 1,860 -> 546 features).

**Models:** Logistic Regression, KNN, K-Means (clustering), SVM, Scratch Logistic Regression (bonus), Hard-Voting Ensemble of LR + KNN + SVM (bonus).

| Model | Validation Acc. | Test Acc. |
|-------|:---------------:|:---------:|
| Logistic Regression | 87.1% | 80.1% |
| KNN | 85.1% | 80.7% |
| K-Means (clusters -> classes) | 74.9% | 71.6% |
| Scratch Logistic Regression | 86.3% | 80.1% |
| **SVM** | 87.4% | **81.9%** |
| Ensemble (Hard voting) | 87.7% | 81.3% |

---

## Part C - SMS Spam Detection

**Pipeline:** text cleaning -> TF-IDF -> Logistic Regression / Linear SVM, with hyperparameters tuned on the validation set (70 / 15 / 15 split).

- **English:** HTML/entity removal, lowercasing, negation handling, stop-word removal, POS-aware lemmatization, near-duplicate removal.
- **Arabic:** normalization, stop-word removal, and stemming (ISRI / Snowball / ARLSTem compared - **Snowball** selected).

| Language | Best model | Test Accuracy | Spam F1 |
|----------|-----------|:-------------:|:-------:|
| English | Linear SVM | 98.2% | 0.915 |
| Arabic | Logistic Regression | 99.3% | 0.993 |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/ML_Project_FCAI.git
cd ML_Project_FCAI
```

### 2. Install dependencies

Python 3.9+ is recommended.

```bash
pip install streamlit scikit-learn numpy pandas joblib opencv-python scikit-image nltk
```

Download the NLTK resources used by the text preprocessing:

```python
import nltk
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger_eng")
```

### 3. Run the app

```bash
cd GUI
streamlit run GUI.py
```

The app opens in your browser with three tabs:

1. **Flower Image Classification** - upload an image, choose a model, see the predicted class and probabilities.
2. **Spam Text Detection** - choose English or Arabic, type a message, and get Spam / Not Spam.
3. **Car Price Prediction** - enter car details (year, odometer, make, type, condition, etc.) and get an estimated price.

>  Make sure the trained models exist in the `models/` folder (they are included in this repo). To retrain them, run the notebooks in each `part_*` folder - each one saves its models for the GUI at the end.

---

## Tech Stack

`Python` · `scikit-learn` · `NumPy` · `pandas` · `OpenCV` · `scikit-image` · `NLTK` · `Streamlit` · `Jupyter`

---

## Team

<!-- Add your team members here -->
- Alaa Ahmed
- Menna Alaa
- Youssef Mazhar
- Ahmed Alaa
- Arwa Mahmoud
- Mohamed Tariq

---

## License

This project was built for educational purposes as part of the Machine Learning course at FCAI.
