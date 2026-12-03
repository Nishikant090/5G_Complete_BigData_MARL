<div align="center">

# 📡 5G Handover Prediction — Big Data + Stacked Ensemble + Multi-Agent RL

**Predicting and optimising cell handovers in 5G/LTE networks from real drive-test logs**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nishikant090/5G_Complete_BigData_MARL/blob/main/5G_Complete_BigData_MARL.ipynb)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark_4.0-E25A1C?style=flat&logo=apachespark&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)

**IIIT Naya Raipur** · Nishikant Kumar · Kushagra Verma · Amar Sinha

</div>

---

## 📌 Problem

When a phone moves, the network must **hand it over** from one cell tower to another. Badly timed handovers cause two costly failures:

| Failure | What happens |
|---|---|
| 🔁 **Ping-pong** | The phone hops to a new cell and quickly back again, wasting signalling resources |
| ❌ **Radio Link Failure (RLF)** | The handover is too late or to the wrong cell, and the connection drops |

Handovers are also **rare** (~3% of samples), which makes them hard to predict.

This project builds an end-to-end pipeline that:

1. **Cleans and labels** raw network logs with **Apache Spark**
2. **Predicts** upcoming handovers with a **stacked ensemble** on 80 temporal features
3. **Learns a handover policy** with **36 independent Q-learning agents** (one per cell) that avoid ping-pong and RLF

---

## 🏗️ Pipeline Architecture

```
 Raw drive-test CSVs (2 files)
            │
            ▼
 ┌─────────────────────────────────────┐
 │ 1. Spark ETL (MapReduce-style)      │  schema normalisation · union + dedup
 │                                     │  unit-stripping UDF · window-based labels
 │                                     │  median imputation
 └─────────────────────────────────────┘
            │
            ├──► 2. Spark MLlib Random Forest  (distributed baseline, raw signals only)
            │
            ▼
 ┌─────────────────────────────────────┐
 │ 3. Temporal feature engineering     │  80 features: lags, derivatives, rolling
 │                                     │  stats, degradation streaks, interactions
 └─────────────────────────────────────┘
            │
            ├──► 4. Stacked ensemble  (ET + RF + MLP + KNN → Logistic Regression)
            │
            └──► 5. Multi-agent Q-learning  (36 per-cell agents, reward-shaped)
                              │
                              ▼
                  6. Evaluation: Supervised vs MARL vs Hybrid
```

| Component | Technology |
|---|---|
| Big-data preprocessing | Apache Spark (PySpark) — MapReduce pattern, window functions |
| Distributed baseline | Spark MLlib Random Forest |
| Feature engineering | Pandas / NumPy / SciPy — 80 temporal features |
| Supervised classifier | Stacked ensemble: Extra Trees + Random Forest + MLP + KNN → Logistic Regression |
| Imbalance handling | Custom SMOTE applied inside each CV fold |
| RL control layer | 36 independent Q-learning agents with experience replay |
| Deployment target | O-RAN Non-RT RIC xApp (conceptual) |

---

## 📊 Dataset

5G/LTE **drive-test logs** collected around IIIT Naya Raipur, in two CSV files.

**Columns (15):** `timestamp`, `deviceid`, `devicemake`, `devicemodel`, `network_provider`, `networktype`, `rsrp`, `rsrq`, `sinr`, `pci`, `downlink_mbps`, `uplink_mbps`, `velocity_km_h`, `latitude`, `longitude`

| Statistic | Value |
|---|---|
| Rows after merge + dedup | **11,093** |
| Unique cells (PCIs) | **182** |
| Handover events | **342 (3.08%)** — ~31:1 class imbalance |
| Ping-pong events | 49 |
| RLF proxy events | 130 |

> Key signals: **RSRP** = signal strength (dBm), **RSRQ** = signal quality (dB), **SINR** = signal-to-noise ratio, **PCI** = ID of the serving cell.

---

## ⚙️ Methodology

### 1. Spark ETL — MapReduce-style preprocessing

- **Extract:** load both CSVs as Spark DataFrames
- **Normalise schema:** lowercase column names, replace special characters, collapse underscores
- **Merge:** `unionByName` on common columns, then `.distinct()` to remove duplicates
- **Map (clean):** a UDF strips units (`" dBm"`, `" dB"`, `" Mbps"`, `" km/h"`) and casts values to float
- **Reduce (label):** time-ordered window functions (`lag`, `lead`, forward-fill) generate the labels:
  - `handover = 1` when the serving PCI changes from the previous sample
  - `is_pingpong = 1` when a handover returns to the PCI from 2–3 samples earlier
  - `is_rlf = 1` (proxy) when a handover is followed by another immediate cell change
- **Impute:** median imputation of signal columns using `percentile_approx`

### 2. Distributed baseline — Spark MLlib Random Forest

Trained on the **4 raw signals only** (RSRP, RSRQ, SINR, velocity) with a time-based split (8,725 train / 2,182 test).

| Metric | Value |
|---|---|
| Accuracy | 96.15% |
| **ROC-AUC** | **0.51** |

👉 **Key insight:** 96% accuracy is meaningless here. Predicting "no handover" every time is already ~97% accurate. The ROC-AUC of 0.51 shows raw snapshot signals carry almost no predictive power, which motivates **temporal features**.

### 3. Temporal feature engineering (80 features)

| Group | Examples |
|---|---|
| Lags | RSRP/RSRQ at t-1, t-2, t-3 … |
| Derivatives | rate of change, acceleration, absolute change |
| Rolling statistics | mean, std, min, max, range over a window |
| Degradation | is-dropping flag, consecutive drop streak, drop rate |
| Stability | rolling variance, rolling slope (linear regression) |
| Thresholds | RSRP danger zone (< −105 dBm), high-speed flag (> 30 km/h) |
| Interactions | **`vel_x_rsrp_drop`** (velocity × \|ΔRSRP\|) — top feature; signal volatility; combined drops; gap from rolling mean |

PCI-based columns are **excluded from features** to prevent label leakage.

### 4. Stacked ensemble

- **Base learners:** Extra Trees (200 trees), Random Forest (200 trees), MLP (256-128-64), KNN (k = 9, distance-weighted)
- **Meta-learner:** Logistic Regression on out-of-fold predictions
- **Validation:** `TimeSeriesSplit(n_splits=5)` on the first 80% of data, so no training on the future
- **Imbalance:** custom **SMOTE** applied **inside each fold only**, so synthetic samples never leak into validation

### 5. Multi-agent Q-learning (MARL)

- **36 agents**, one per cell with more than 2 handovers in the data
- **State (225 discrete states):** binned RSRP (5) × RSRQ (5) × velocity (3) × RSRP trend (3)
- **Actions:** `0 = stay`, `1 = handover`
- **Reward shaping:**

| Situation | Reward |
|---|---|
| Correct handover | +8 |
| …that causes RLF | −10 |
| …that causes ping-pong | −8 |
| Unnecessary handover | −1 |
| Missed handover | −6 |
| Correctly stays | +0.2 |

- **Learning:** α = 0.12, γ = 0.90, ε-greedy with decay (0.995), experience replay (batch 64), clipped TD updates, and a shared global-reward term (0.15) for cooperation
- **Training:** 80 episodes on 8,703 samples (16,200 Q-parameters in total)

---

## 📈 Results

Held-out test set: final 20% of the timeline (2,176 samples, 45 handovers).

| Metric | Spark RF (baseline) | Stacked Ensemble | **MARL** | Hybrid |
|---|:---:|:---:|:---:|:---:|
| Accuracy | 0.9615 | 0.9756 | **0.9936** | 0.9752 |
| **Binary F1 (handover)** | — | 0.6294 | **0.8158** | 0.6197 |
| Macro F1 | 0.9597 | 0.8084 | **0.9063** | 0.8034 |
| Precision | — | 0.4592 | **1.0000** | 0.4536 |
| Recall | — | **1.0000** | 0.6889 | 0.9778 |
| ROC-AUC | 0.5098 | 0.9946 | 0.9186 | **0.9947** |
| AUPRC | — | **0.7232** | 0.7015 | 0.7139 |
| Ping-pong rate | — | 0.00046 | **0.00000** | — |
| RLF rate | — | 0.00184 | **0.00000** | — |

**Stacked-ensemble confusion matrix:** TN = 2078 · FP = 53 · FN = 0 · TP = 45

### Takeaways

- **Temporal features matter:** ROC-AUC jumps from **0.51 → 0.99** when moving from raw signals to engineered temporal features.
- **The ensemble is a safe detector:** it catches **every** handover (recall 1.0) but raises false alarms (precision 0.46).
- **MARL is a precise controller:** every handover it triggers is correct (precision 1.0), and it produced **zero ping-pong and zero RLF events** on the test set, at the cost of missing some handovers (recall 0.69).
- Together they suggest a practical design: the **ensemble as an early-warning layer** and **RL agents as the decision layer**.

---

## 🖼️ Figures

The notebook generates and saves:

- **Figure 1:** Dataset EDA (class distribution, RSRP by class, network-type split)
- **Figure 2:** ROC and Precision-Recall curves for the supervised ensemble
- **Figure 5:** MARL training curves

---

## 🚀 How to Run

**Option 1 — Google Colab (recommended)**

1. Click the **Open in Colab** badge above
2. Run **Cell 0** to install dependencies (PySpark, scikit-learn, pandas, SciPy, seaborn)
3. In **Cell 1**, upload the two network-log CSV files (or mount Google Drive and set `FILE1` / `FILE2`)
4. Run all remaining cells. Outputs are zipped into `5G_MARL_Complete_Results.zip`

**Option 2 — Local**

```bash
git clone https://github.com/Nishikant090/5G_Complete_BigData_MARL.git
cd 5G_Complete_BigData_MARL
pip install pyspark pandas numpy scipy scikit-learn matplotlib seaborn jupyter
jupyter notebook 5G_Complete_BigData_MARL.ipynb
```

> Requires **Java 17+** for PySpark. Replace the Colab upload cell with local file paths.

---

## 📁 Repository Structure

```
5G_Complete_BigData_MARL/
├── 5G_Complete_BigData_MARL.ipynb   # Full pipeline: Spark ETL → features → ensemble → MARL → evaluation
└── README.md
```

---

## ⚠️ Limitations & Future Work

- Spark runs in **local mode** here. The pipeline is written to scale to cluster-level, network-wide logs.
- RLF is a **proxy label** derived from rapid successive cell changes, not from true radio-failure reports.
- The test set has few ping-pong/RLF events, so the 100% reduction is **promising but needs validation** on larger data.
- **Next steps:** sequence models (LSTM/Transformer) for signal forecasting, larger multi-operator datasets, and packaging the policy as an O-RAN xApp.

---

## 👥 Authors

**Nishikant Kumar** · Kushagra Verma · Amar Sinha
B.Tech Data Science & AI, IIIT Naya Raipur

[![GitHub](https://img.shields.io/badge/GitHub-Nishikant090-181717?style=flat&logo=github)](https://github.com/Nishikant090)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Nishikant_Kumar-0077B5?style=flat&logo=linkedin)](https://www.linkedin.com/in/nishikant-kumar-650290290)
