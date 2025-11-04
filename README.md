# Task: SWAG-Calibrated Bayesian Neural Network for Land-Use Classification

## Goal

Implement a **Bayesian Neural Network (BNN)** using **SWA-Gaussian (SWAG)** to:

* Classify 60×60 RGB satellite images into one of six land-use classes.
* Output either a class label or **“don’t know”** for each test sample.
* Produce **well-calibrated** confidence estimates and **detect ambiguous/hard** images via low confidence.

---

## Background

### MAP view of (non-approximate) BNNs

Estimate network parameters by MAP:
[
\hat{\theta}
=\arg\min_{\theta}\big(-\log p(\theta)-\sum_{i=1}^n \log p(y_i\mid x_i,\theta)\big).
]

Exact posteriors/predictives are intractable → use **approximate inference**.

### SWA & SWAG

* **SWA** (Stochastic Weight Averaging): averages weights over SGD trajectory.
* **SWAG** (SWA-Gaussian): fits a (diagonal or low-rank+diagonal) Gaussian to weight trajectories to approximate a posterior; sample weights for **Bayesian model averaging**.

### Calibration

Model outputs (h(X)=(\hat{Y},\hat{P})) with label (\hat{Y}\in{0,\dots,5}) and confidence (\hat{P}\in[0,1]).
Perfect calibration:
[
\mathbb{P}(\hat{Y}=Y\mid \hat{P}=p)=p,\quad \forall p\in[0,1].
]

---

## Problem Setup

### Data

* Inputs: (X\in\mathbb{R}^{3}\times \mathbb{R}^{60}\times \mathbb{R}^{60}) (RGB satellite images).
* Labels: (\mathcal{Y}={0,\dots,5}) (single label per training image).
* Train set: **1800** well-defined images (one class each).
* Validation: **20** well-defined per class + **20** ambiguous images (tiny → beware overfitting).
* Test: may include **ambiguous/mixed** land-use and **snow/clouds** (no snow/cloud flags provided).

Ambiguity motivates **don’t know** and **calibrated confidence**.

---

## What You Must Build

1. **Read SWAG**

   * Study Maddox et al. (2019); skim Izmailov et al. (2018) for SWA tricks.

2. **Implement SWAG-Diagonal**

   * Follow `TODO(1)` markers in `solution.py`.

3. **Implement Full SWAG & Improve Calibration**

   * Extend to full SWAG (low-rank + diagonal).
   * Improve cost via, e.g.:

     * Post-hoc calibration (e.g., temperature scaling) on validation set,
     * Decision rules mapping confidence to label vs **“don’t know”**,
     * Sensible SWAG hyperparameters.
   * See `TODO(2)` hints in `solution.py`.

4. **Runtime/Constraints**

   * **CPU-friendly**: Beating baseline must be achievable in minutes.
   * Use the **provided small pretrained network**; **do not** change architecture or redo MAP training.
   * Do **not** modify files other than `solution.py` (except spots marked `# TODO`).

5. **Interface/Codebase**

   * Work mainly in class `SWAInferenceHandler` in `solution.py`.
   * PyTorch is used throughout (see PyTorch quickstart if needed).

---

## Metrics & Scoring

* **Primary score:** *Prediction cost* per test item (class vs “don’t know”), as defined by the handout’s evaluation script.
* **Calibration penalty:** Add penalty if calibration is poor via **Expected Calibration Error (ECE)** below.

### Empirical ECE (with (M) bins)

Let (B_m={i:\hat{p}*i\in I_m}), where (I_m=\big(\frac{m-1}{M},\frac{m}{M}\big]).
[
\text{acc}(B_m)=\frac{1}{|B_m|}\sum*{i\in B_m}\mathbf{1}{\hat{y}*i=y_i},\qquad
\text{conf}(B_m)=\frac{1}{|B_m|}\sum*{i\in B_m}\hat{p}*i.
]
[
\widehat{\mathrm{ECE}}=\sum*{m=1}^{M}\frac{|B_m|}{n}; \big|\text{acc}(B_m)-\text{conf}(B_m)\big|.
]
An implementation of empirical ECE is provided in `util.py`. (Validation set may be used for calibration only—**not** for running SWAG.)

---

## Deliverables

* Completed `solution.py` implementing:

  * SWAG-Diagonal and full SWAG sampling/averaging,
  * Inference producing ((\hat{Y},\hat{P})) and “don’t know” decisions,
  * Any post-hoc calibration and tuned hyperparameters you choose.
* No changes to other handout files (except marked `# TODO` regions).
* A model that **beats the baseline** within the stated compute limits and exhibits **good calibration** (low ECE).
