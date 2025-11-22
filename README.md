# Smart Building Occupancy & Energy Optimization (Time-Series ML & Deep Learning)

This project is not a toy Kaggle classification.  
It’s a **sensor-driven, time-series problem** around **smart buildings, occupancy prediction, and energy optimization** – using **classical ML**, **deep learning (LSTM)**, and real data cleaning/end-to-end workflow.

If you’re a recruiter or hiring manager, this repo is meant to show you that I can:

- Handle **messy sensor data** (outliers, missing values, imbalance).
- Build **proper time-series pipelines** (lags, windows, scaling).
- Train, tune, and compare **ML and DL models**.
- Ship a **reproducible notebook + trained model** that someone else can actually run.

---

## 1. TL;DR for busy reviewers

**Problem**  
Use sensor data from a building (CO₂, temperature, humidity, etc.) to predict **occupancy patterns** and support **energy-efficient control** (e.g., HVAC optimization).

**What’s here**

- Cleaned and engineered datasets:
  - Raw → after outlier handling → final feature matrix.
- One main notebook:
  - Full pipeline from data cleaning to model evaluation.
- A trained LSTM model:
  - Saved as `final_lstm_model.h5` for direct reuse.

**What this demonstrates**

- Solid understanding of **time-series modeling**.
- Ability to combine **EDA + feature engineering + ML + DL**.
- Pragmatic approach: start simple, iterate, benchmark, then add complexity only when it pays off.

If you only have 5–10 minutes, jump to:

- `notebooks/Surabhi_FT.ipynb` – scroll through:
  - Data cleaning
  - Feature engineering
  - Model comparison
  - Final LSTM evaluation

---

## 2. What this project shows about my skills

**End-to-end ownership**

- Took messy CSVs, turned them into a **clean, model-ready dataset**.
- Built and compared multiple models instead of marrying the first one that worked.
- Left a clear pipeline so someone else can pick it up or extend it.

**Time-series / sensor mindset**

- Treated data as sequences, not just rows.
- Used **lags**, **rolling features**, and proper scaling.
- Thought about **temporal leakage** and avoided “look into the future” mistakes.

**Modeling depth**

- Baseline models (Logistic Regression, trees) for sanity checks.
- Strong ML models: Random Forest, Gradient Boosting, XGBoost.
- Deep learning with **LSTM** on sequential data.
- Saved a **trained model** for downstream usage (API/app deployment is the next obvious step).

**Engineer attitude**

- Structured repo.
- Requirements file.
- Reproducible notebook.
- Enough documentation to understand decisions without digging through every cell.

---

## 3. Project Overview

### Problem description

Traditional building control systems are dumb: fixed schedules, static thresholds, and no real understanding of how people actually use the space. That means wasted energy and poor comfort.

This project uses **multi-sensor data** to:

- Learn **occupancy patterns** over time.
- Support **energy-aware decisions** (e.g. pre-cooling, adaptive ventilation).
- Build models that could be integrated into a smart-building stack.

### Data (high-level)

Data comes from building-level sensors measuring things like:

- CO₂ concentration
- Temperature
- Humidity
- Possibly other occupancy-related signals

Files:

- `data/afteroutliers.csv`  
  Dataset after outlier detection/removal.
- `data/clean_output.csv`  
  Cleaned dataset (missing values handled, basic preprocessing).
- `data/Final_dataset.csv`  
  Final feature matrix used for training (after feature engineering).

Targets are occupancy/usage-related labels (e.g. occupied vs not occupied, or related energy-demand states).

---

## 4. Methods & Approach

### Data cleaning & preprocessing

In `Surabhi_FT.ipynb`, the pipeline includes:

- **Outlier handling**  
  Identify and remove/extreme-clip abnormal sensor readings using statistical rules.
- **Missing values**  
  Imputation strategies (e.g. interpolation, median/mean) instead of lazy row dropping.
- **Scaling**  
  Standardization / min-max scaling to keep ML/DL training stable.
- **Train/test split**  
  Done with time-awareness to avoid peeking into the future.

### Feature engineering

Typical steps you’ll find in the notebook:

- **Time-based features**
  - Lag features (previous time steps of CO₂, temperature, etc.).
  - Window statistics (rolling mean / max / min).
- **Interaction features**
  - Combining variables like temperature × CO₂, or humidity × time-of-day if needed.
- **Label balancing**
  - If occupancy states are imbalanced, techniques like **SMOTE** can be used on the training set to avoid trivial majority-class models.

### Models

The notebook experiments with multiple families of models:

1. **Classical ML**
   - Logistic Regression
   - Decision Tree
   - Random Forest / Gradient Boosting
   - XGBoost (where useful)

2. **Deep Learning – LSTM**
   - Sequential model on time-windowed sensor data.
   - Captures temporal dependencies that static ML models miss.
   - Trained model exported as:
     - `models/final_lstm_model.h5`

3. **Model selection**
   - Baselines first for reference.
   - Tree-based models for robustness.
   - LSTM as a heavier but more expressive sequence model.
   - Final comparison based on:
     - Accuracy
     - Precision / Recall / F1
     - ROC-AUC (where applicable)

---

## 5. Results (short version)

Exact numbers are in the notebook, but in broad terms:

- Classical models (Random Forest / Gradient Boosting) already perform well and are easy to reason about.
- The **LSTM model** improves performance on more complex occupancy patterns, especially when the recent history matters more than static values.
- The trained LSTM (`final_lstm_model.h5`) represents the best-performing configuration chosen in this project.

The key point: there’s a **clear, measured improvement curve** from baseline → classical ML → LSTM, not just random model hopping.

---

## 6. Repository Structure

```text
smart-building-occupancy-ml/
├── data/
│   ├── afteroutliers.csv
│   ├── clean_output.csv
│   └── Final_dataset.csv
├── models/
│   └── final_lstm_model.h5        # trained LSTM model
├── notebooks/
│   └── Surabhi_FT.ipynb           # main end-to-end pipeline
├── thesis_docs/
│   ├── Suarbhi Research paper.docx
│   └── SurabhiMastertehsis.bib
├── README.md
└── requirements.txt
If you’re evaluating this repo:

Start with notebooks/Surabhi_FT.ipynb.

Then glance at models/final_lstm_model.h5 if you care about saved artifacts.

Thesis docs are there for extra context, not required to understand the code.

7. How to Run This Project
1. Clone
git clone https://github.com/<your-username>/<this-repo-name>.git
cd <this-repo-name>

2. Create & activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

3. Install dependencies
pip install -r requirements.txt


(If anything is missing, it’s easy to add – but this covers the core stack.)

4. Start Jupyter and run the notebook
jupyter lab
# or
jupyter notebook


Then open:

notebooks/Surabhi_FT.ipynb

Run it top to bottom:

Data loading

Cleaning

Feature engineering

Model training

Evaluation