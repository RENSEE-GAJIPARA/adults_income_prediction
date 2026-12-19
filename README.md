<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:CC0000,100:2C2C2C&height=230&section=header&text=Adult%20Income%20Prediction&fontSize=52&fontColor=ffffff&fontAlignY=38&animation=fadeIn&desc=Deep%20Learning%20ANN%20%C2%B7%20Activations%20%C2%B7%20Initialisers%20%C2%B7%20Loss%20%C2%B7%20BatchNorm%20%C2%B7%20Optimisers&descSize=16&descAlignY=60" alt="banner"/>
</p>

<p align="center">
  <a href="https://github.com/RENSEE-GAJIPARA"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=CC0000&center=true&vCenter=true&width=760&lines=Will+this+person+earn+more+than+%2450K%3F;A+Keras+ANN+built+one+design+choice+at+a+time;ReLU+%7C+He+Init+%7C+BatchNorm+%7C+Adam+%7C+Weighted+BCE;Final+model%3A+F1+0.686+%C2%B7+Recall+0.826+%C2%B7+AUC+0.905" alt="Typing SVG"/></a>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-CC0000?style=for-the-badge&logo=python&logoColor=white"/></a>
  <a href="https://www.tensorflow.org/"><img src="https://img.shields.io/badge/TensorFlow-Keras-2C2C2C?style=for-the-badge&logo=tensorflow&logoColor=white"/></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-Preprocessing-CC0000?style=for-the-badge&logo=scikitlearn&logoColor=white"/></a>
  <a href="https://jupyter.org/"><img src="https://img.shields.io/badge/Jupyter-Notebook-2C2C2C?style=for-the-badge&logo=jupyter&logoColor=white"/></a>
  <img src="https://img.shields.io/badge/Task-Binary%20Classification-CC0000?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Samples-45%2C222-2C2C2C?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Final%20F1-0.686-CC0000?style=for-the-badge"/>
</p>

<p align="center">
  <a href="#-overview"><img src="https://img.shields.io/badge/Overview-CC0000?style=flat-square"/></a>
  <a href="#-dataset"><img src="https://img.shields.io/badge/Dataset-2C2C2C?style=flat-square"/></a>
  <a href="#-preprocessing"><img src="https://img.shields.io/badge/Preprocessing-CC0000?style=flat-square"/></a>
  <a href="#-the-build_ann-function"><img src="https://img.shields.io/badge/build__ann()-2C2C2C?style=flat-square"/></a>
  <a href="#-the-six-topics"><img src="https://img.shields.io/badge/Six%20Topics-CC0000?style=flat-square"/></a>
  <a href="#-results"><img src="https://img.shields.io/badge/Results-2C2C2C?style=flat-square"/></a>
  <a href="#-video-walkthrough"><img src="https://img.shields.io/badge/Video-CC0000?style=flat-square"/></a>
  <a href="#-how-to-run"><img src="https://img.shields.io/badge/How%20to%20Run-2C2C2C?style=flat-square"/></a>
</p>

---

## 📌 Overview

This project predicts whether a person earns **more than $50K per year** from 1994 US Census records, using a fully connected **Artificial Neural Network (ANN)** in Keras. Instead of tuning one model blindly, every experiment changes **exactly one thing at a time** through a single reusable `build_ann()` function, so each result can be traced to one design choice.

> 🎯 **Goal:** understand *why* each choice matters for tabular ANN training, not just *how* to code it.

| 🔬 Topic | ❓ Question answered |
|---|---|
| **Activation functions** | Do dead neurons or vanishing gradients show up? Which activation is best? |
| **Weight initialisation** | Why do zeros fail, and how do Glorot and He differ? |
| **Loss functions** | Is BCE the right tool? Do class weights or focal loss help an imbalanced target? |
| **Batch Normalisation** | Does it speed up training, and does it regularise? |
| **Optimisers** | How do SGD, Momentum, RMSprop and Adam compare, and how sensitive are they to learning rate? |
| **Final model** | What happens when the best choices are combined? |

### 🏆 Headline result

<p align="center">

| Final Combined ANN | F1 (>50K) | Recall (>50K) | Precision (>50K) | Accuracy | ROC-AUC |
|:-:|:-:|:-:|:-:|:-:|:-:|
| **ReLU · He Normal · BatchNorm · Adam · Weighted BCE** | **0.6859** | **0.8256** | 0.5867 | 0.8126 | 0.9051 |
| Baseline (ReLU · Glorot · Adam · BCE) | 0.6331 | 0.5611 | 0.7263 | 0.8388 | 0.8927 |

</p>

> ⚠️ **Why F1 and not accuracy?** The target is imbalanced (~75% `<=50K`, ~25% `>50K`), so a model that always predicts `<=50K` already scores ~75% accuracy. All comparisons therefore focus on **Precision, Recall and F1 of the minority class (>50K)**.

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Name** | Adult Income Dataset (a.k.a. Census Income Dataset) |
| **Origin** | 1994 US Census database, extracted by Barry Becker, donated to the UCI Machine Learning Repository |
| **UCI page** | <a href="https://archive.ics.uci.edu/dataset/2/adult">archive.ics.uci.edu/dataset/2/adult</a> |
| **Kaggle copy used** | <a href="https://www.kaggle.com/datasets/wenruliu/adult-income-dataset">kaggle.com/datasets/wenruliu/adult-income-dataset</a> (`adult.csv`) |
| **Raw size** | 48,842 rows × 15 columns |
| **After cleaning** | 45,222 rows × 13 columns (7.4% of rows had `?` and were dropped) |
| **After encoding** | 42 input features |
| **Target** | `income` → `<=50K` (0, 75.2%) vs `>50K` (1, 24.8%) |

<details>
<summary><b>📖 Column reference (click to expand)</b></summary>
<br/>

| Column | Type | Used? | Notes |
|---|---|:-:|---|
| `age` | numeric | ✅ | scaled |
| `workclass` | categorical | ✅ | contains `?` |
| `fnlwgt` | numeric | ❌ | census sampling weight, not a personal attribute |
| `education` | categorical | ❌ | duplicate of `educational-num` |
| `educational-num` | numeric | ✅ | ordered 1 to 16, scaled |
| `marital-status`, `relationship`, `race`, `gender` | categorical | ✅ | one-hot |
| `occupation` | categorical | ✅ | contains `?` |
| `capital-gain`, `capital-loss`, `hours-per-week` | numeric | ✅ | scaled |
| `native-country` | categorical | ✅ | rare countries pooled into `Other`, contains `?` |
| `income` | target | 🎯 | `>50K` encoded as 1 |

</details>

---

## 🧹 Preprocessing

```mermaid
flowchart LR
    A[("adult.csv<br/>48,842 rows")] --> B["Strip whitespace<br/>'?' → NaN"]
    B --> C["Drop NaN rows<br/>45,222 rows"]
    C --> D["Drop fnlwgt<br/>and education"]
    D --> E["One-hot encode<br/>drop_first=True<br/>42 features"]
    E --> F["Stratified split<br/>80 / 20, seed 42"]
    F --> G["StandardScaler<br/>numeric cols only<br/>fit on train"]
    G --> H(["ANN training"])
    style A fill:#2C2C2C,color:#fff
    style H fill:#CC0000,color:#fff
```

1. **Missing values:** `?` is replaced with `NaN` and those rows are dropped. The affected columns are high-cardinality categoricals, so mode imputation would invent information.
2. **Redundant columns:** `fnlwgt` (survey weight) and `education` (duplicate of `educational-num`) are removed.
3. **One-hot encoding:** `pd.get_dummies(drop_first=True)` on all categorical columns.
4. **Stratified split:** `train_test_split(test_size=0.2, random_state=42, stratify=y)` keeps the 75/25 ratio in both sets.
5. **Scaling:** `StandardScaler` on the five numeric columns only, **fitted on the training set** and applied to the test set, so no test information leaks into training.

<table><tr>
<td align="center" width="50%"><img src="images/eda_correlation_heatmap.png" alt="Correlation heatmap"/><br/><sub><b>Education, age, hours and capital gain correlate most with income (r ≈ 0.22 to 0.33); predictors are only weakly correlated with each other.</b></sub></td>
<td align="center" width="50%"><img src="images/baseline_confusion_matrix.png" alt="Baseline confusion matrix"/><br/><sub><b>Baseline confusion matrix: 984 high earners are missed (low recall), the cost of class imbalance.</b></sub></td>
</tr></table>

---

## 🧱 The `build_ann()` function

Every experiment calls this one function and changes only one argument.

```python
def build_ann(input_dim, hidden_units=[128, 64], activation='relu', initializer='glorot_uniform',
              use_batch_norm=False, optimizer='adam', loss='binary_crossentropy'):
    ...  # Dense -> (BatchNorm) -> Activation blocks, then Dense(1, sigmoid)
```

| Parameter | Default | Meaning |
|---|---|---|
| `input_dim` | – | number of input features (42 after encoding) |
| `hidden_units` | `[128, 64]` | neurons in each hidden layer |
| `activation` | `'relu'` | hidden activation: `relu`, `tanh`, `sigmoid`, `elu` |
| `initializer` | `'glorot_uniform'` | kernel initialiser: Glorot / He (uniform or normal) / zeros |
| `use_batch_norm` | `False` | `True` builds Dense → BatchNorm → Activation blocks |
| `optimizer` | `'adam'` | optimiser name or `keras.optimizers` instance |
| `loss` | `'binary_crossentropy'` | loss name or custom callable such as focal loss |

**Baseline architecture:** `Input(42) → Dense(128, ReLU) → Dense(64, ReLU) → Dense(1, sigmoid)` with **13,825 parameters**.

---

## 🧠 The six topics

<details open>
<summary><b>1️⃣ Activation functions</b> (ReLU · Tanh · Sigmoid · ELU)</summary>
<br/>

ReLU is cheap and does not saturate for positive inputs, but can "die" for negative ones; ELU keeps a small non-zero gradient there. Sigmoid and Tanh saturate, which shrinks gradients layer by layer.

**Findings:** 62% of first-layer ReLU outputs were zero, but **0 of 128 neurons were fully dead**. ELU gave the best validation and test results among the four activations in this run.

<table><tr>
<td align="center" width="55%"><img src="images/activation_comparison.png" alt="Activation comparison"/><br/><sub><b>All four activations reach about 84 to 85% validation accuracy; training accuracy keeps rising while validation stays flat (over-fitting).</b></sub></td>
<td align="center" width="45%"><img src="images/relu_activation_distribution.png" alt="ReLU activation distribution"/><br/><sub><b>Mean ReLU activation per neuron: every neuron fires for some inputs, none are dead.</b></sub></td>
</tr></table>
</details>

<details>
<summary><b>2️⃣ Weight initialisation</b> (Glorot · He · Zeros)</summary>
<br/>

Glorot sets Var(W) = 2/(fan_in + fan_out) for tanh/sigmoid; He sets Var(W) = 2/fan_in to compensate for ReLU zeroing half the signal. All-zero weights keep every neuron identical, so the network never learns.

**Findings:** **Zeros stayed at the 75% majority-class rate for all 50 epochs.** On this shallow network the four proper initialisers behaved almost identically; the advantage of He grows with depth.

<p align="center"><img src="images/weight_distributions.png" width="85%" alt="Weight distributions"/><br/><sub><b>He Normal starts wider (std 0.217) than Glorot Uniform (std 0.108), matching theory (dashed); after training both have spread out.</b></sub></p>
</details>

<details>
<summary><b>3️⃣ Loss functions</b> (BCE · MSE · Weighted BCE · Focal)</summary>
<br/>

BCE is the likelihood of a Bernoulli target and its logit gradient is simply `p − y`; MSE adds a saturating `p(1−p)` factor. Weighted BCE and focal loss re-balance the minority class.

**Findings:** **Weighted BCE raised recall from 0.56 to 0.78 and F1 from 0.633 to 0.675.** Focal loss with the prescribed α = 0.25 *down-weights* the positive class and fell to recall 0.36.

<p align="center"><img src="images/loss_f1_comparison.png" width="70%" alt="BCE vs MSE"/><br/><sub><b>Validation F1 of BCE vs MSE over 50 epochs: the gap is small compared with seed-to-seed noise on this easy-to-fit data.</b></sub></p>
</details>

<details>
<summary><b>4️⃣ Batch Normalisation</b> (placement · γ and β)</summary>
<br/>

BatchNorm normalises each mini-batch's pre-activations and learns a scale γ and shift β; at inference it uses stored running statistics (the non-trainable parameters in `model.summary()`).

**Findings:** BatchNorm lowered training loss faster (0.196 vs 0.247) but **widened** the train–validation gap (0.077 vs 0.039): with no early stopping it over-fits faster. No neuron was gated off (γ between 0.78 and 1.30).
</details>

<details>
<summary><b>5️⃣ Optimisers</b> (SGD · Momentum · RMSprop · Adam)</summary>
<br/>

Momentum smooths the gradient direction, RMSprop adapts the step per parameter, and Adam combines both (β₁ = 0.9 first moment, β₂ = 0.999 second moment, with bias correction).

**Findings:** RMSprop reached 83% validation accuracy in the fewest mini-batch steps (80) versus 368 for vanilla SGD. After a fixed 50 epochs vanilla SGD had the best F1 only because it over-fits more slowly.

<p align="center"><img src="images/optimiser_convergence.png" alt="Optimiser convergence"/><br/><sub><b>Left: validation accuracy over 50 epochs. Right: zoom on the first 600 mini-batches, where adaptive optimisers converge much faster.</b></sub></p>
</details>

<details>
<summary><b>6️⃣ Final combined model</b></summary>
<br/>

**ReLU + He Normal + BatchNorm + Adam + Weighted BCE**, trained for 80 epochs with the weights restored from the best validation-F1 epoch (selected on validation data only, never the test set). It achieved the **highest F1 of all models: 0.6859**.

<p align="center"><img src="images/final_training_curves.png" width="85%" alt="Final training curves"/><br/><sub><b>Validation loss bottoms out within the first few epochs while training loss keeps falling, which is why the best-epoch weights are restored.</b></sub></p>
</details>

---

## 📈 Results

All metrics are on the held-out **test set** (9,045 samples) and refer to class 1 (>50K) unless stated.

| # | Model | Activation | Init | Loss | BN | Optimizer | Acc | Prec (1) | Recall (1) | F1 (1) | ROC-AUC |
|:-:|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | Baseline (Task 2) | ReLU | Glorot Uniform | BCE | No | Adam | 0.8388 | 0.7263 | 0.5611 | 0.6331 | 0.8927 |
| 2 | Best Activation: ELU (Task 3) | ELU | Glorot Uniform | BCE | No | Adam | 0.8452 | 0.7658 | 0.5410 | 0.6341 | 0.9065 |
| 3 | Best Initialiser: He Normal (Task 4) | ReLU | He Normal | BCE | No | Adam | 0.8369 | 0.7185 | 0.5624 | 0.6310 | 0.8922 |
| 4 | MSE loss (Task 5) | ReLU | He Normal | MSE | No | Adam | 0.8392 | 0.7394 | 0.5428 | 0.6260 | 0.8952 |
| 5 | Weighted BCE (Task 5) | ReLU | He Normal | Weighted BCE | No | Adam | 0.8133 | 0.5938 | 0.7810 | 0.6746 | 0.8945 |
| 6 | Focal Loss γ=2, α=0.25 (Task 5) | ReLU | He Normal | Focal (γ=2, α=0.25) | No | Adam | 0.8214 | 0.8126 | 0.3635 | 0.5023 | 0.8875 |
| 7 | BatchNorm model (Task 6) | ReLU | He Normal | BCE | Yes | Adam | 0.8375 | 0.7570 | 0.5071 | 0.6074 | 0.8843 |
| 8 | Best Optimiser: SGD (vanilla) (Task 7) | ReLU | He Normal | BCE | Yes | SGD | 0.8517 | 0.7521 | 0.5995 | 0.6672 | **0.9078** 🏆 |
| 9 | Final Combined (Task 7) | ReLU | He Normal | Weighted BCE | Yes | Adam | 0.8126 | 0.5867 | 0.8256 | **0.6859** 🏆 | 0.9051 |

<sub>🏆 marks the best value in the column. Best F1 comes from the combined model; the best ROC-AUC from SGD with BatchNorm.</sub>

### 🔑 Key takeaways

- 🥇 **Handling imbalance in the loss mattered most.** Weighted BCE added about +0.04 F1 and +0.22 recall over plain BCE with the same initialiser.
- 📉 **ROC-AUC barely moves across losses** (about 0.88 to 0.91): re-weighting shifts the decision trade-off more than the ranking quality.
- ⚠️ **Over-fitting dominates after the first few epochs** for every model, so fixed-epoch comparisons partly measure how slowly a configuration over-fits.
- 🧪 **Focal loss with α = 0.25 hurt the minority class**, and BatchNorm without early stopping lowered test F1; both are reported as measured.
- 🔢 **Seed noise is about ±0.02 F1**, so differences smaller than that (for example ReLU vs ELU, He vs Glorot) should not be over-interpreted.

---

## 🎥 Video walkthrough

> 📹 **Video link:** <a href="PASTE_YOUR_VIDEO_LINK_HERE">PASTE_YOUR_VIDEO_LINK_HERE</a>

<p align="center"><img src="https://img.shields.io/badge/Video-Face%20%2B%20Screen%20Walkthrough-CC0000?style=for-the-badge&logo=youtube&logoColor=white"/></p>

---

## 📁 Repository structure

```
PR1/
├── dataset/        adult.csv
├── notebook/       adults_income_prediction.ipynb  (+ HTML export)
├── images/         all result figures used in this README
├── plots/          generated plot files
├── requirements.txt
└── README.md
```

## 🚀 How to run

```bash
git clone https://github.com/RENSEE-GAJIPARA/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
jupyter notebook notebook/adults_income_prediction.ipynb   # Restart & Run All (about 40 min on a 2-core CPU)
```

> The notebook reads the data from `../dataset/adult.csv`, so run it from inside the `notebook/` folder.

## 🛠️ Tech stack

<p>
  <img src="https://img.shields.io/badge/Python-CC0000?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-2C2C2C?style=flat-square&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Keras-CC0000?style=flat-square&logo=keras&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-2C2C2C?style=flat-square&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/pandas-CC0000?style=flat-square&logo=pandas&logoColor=white"/>
  <img src="https://img.shields.io/badge/NumPy-2C2C2C?style=flat-square&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/Matplotlib-CC0000?style=flat-square"/>
  <img src="https://img.shields.io/badge/Seaborn-2C2C2C?style=flat-square"/>
  <img src="https://img.shields.io/badge/SciPy-CC0000?style=flat-square&logo=scipy&logoColor=white"/>
</p>

## 👤 Author

<p align="center">
  <b>RENSEE GAJIPARA</b><br/>
  B.Tech in Artificial Intelligence &amp; Data Science · SCET, Surat (2023 to 2027)<br/><br/>
  <a href="https://github.com/RENSEE-GAJIPARA"><img src="https://img.shields.io/badge/GitHub-RENSEE--GAJIPARA-2C2C2C?style=for-the-badge&logo=github&logoColor=white"/></a>
  <a href="https://www.linkedin.com/in/rensee-gajipara"><img src="https://img.shields.io/badge/LinkedIn-Rensee%20Gajipara-CC0000?style=for-the-badge&logo=linkedin&logoColor=white"/></a>
  <a href="mailto:renseegajipara@gmail.com"><img src="https://img.shields.io/badge/Gmail-renseegajipara@gmail.com-2C2C2C?style=for-the-badge&logo=gmail&logoColor=white"/></a>
</p>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:2C2C2C,100:CC0000&height=120&section=footer" alt="footer"/>
</p>
