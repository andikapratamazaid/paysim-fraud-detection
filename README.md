# Mobile Money Fraud Detection - PaySim

![Python](https://img.shields.io/badge/Python-3.11-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Kaggle](https://img.shields.io/badge/Data-Kaggle-20BEFF) ![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

PaySim (`ealaxi/paysim1` on Kaggle) is a synthetic mobile-money transaction log modelled on real East-African mobile money behaviour: **6,362,620 transactions** over 744 hourly steps, of which **8,213 (0.129%) are fraud**.

**Business question.** A fraud team can only review a limited number of alerts per day. Which model catches the most fraud *inside that alert budget*, and at what score threshold is the decision cheapest?

> **Read the limitations before quoting the scores.** PaySim fraud follows a fixed script and leaves deterministic balance traces, so the models below score close to perfect. That is a property of the simulator, not of real fraud, and this project says so wherever the numbers appear. Its value is the evaluation practice: time-based split, PR-AUC instead of accuracy, alert-budget precision, cost-based thresholds, and an ablation.

## Fraud lives in two transaction types

| Type | Transactions | Fraud | Fraud rate |
|---|---:|---:|---:|
| TRANSFER | 532,909 | 4,097 | 0.769% |
| CASH_OUT | 2,237,500 | 4,116 | 0.184% |
| CASH_IN | 1,399,284 | 0 | 0% |
| PAYMENT | 2,151,495 | 0 | 0% |
| DEBIT | 41,432 | 0 | 0% |

Modelling is scoped to the **2,770,409 TRANSFER and CASH_OUT rows**; including the zero-fraud types would inflate every metric.

![Fraud by type](charts/fraud_by_type.png)

The simulator's own rule flag is a cautionary tale: `isFlaggedFraud` (meant to mark transfers above 200,000) fires **16 times in 6.36 million transactions**. All 16 are truly fraud, but that is **0.2% of all fraud**, while 1,673,570 transactions exceed 200,000 and 5,471 frauds sit above that line unflagged.

## Setup: features and a time split

Features expose the bookkeeping trail PaySim fraud leaves: `errorOrig` and `errorDest` (balance changes that do not add up), `drained` (sender emptied to exactly 0), `amountRatio` (amount relative to sender balance), plus raw balances, amount, hour of day, and type.

**Time split** at step 594: train on 2,719,123 transactions (6,559 fraud, 0.24%), test on the last ~6.2 days, 51,286 transactions (1,654 fraud). The simulation tail is low-volume but fraud-dense (3.2% fraud), and the metrics below describe that regime; this is stated rather than hidden.

## Results (test period)

| Model | ROC-AUC | PR-AUC | Precision @ 620 alerts | Fraud caught in budget | Total cost at best threshold |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | 1.000 | **1.000** | **1.000** | **620 / 1,654** | **1,250** |
| Gradient Boosting (HistGB) | 0.994 | 0.986 | 0.990 | 614 / 1,654 | 24,175,534 |
| Logistic Regression | 0.993 | 0.921 | 1.000 | 620 / 1,654 | 34,999,539 |
| Gradient Boosting, no balance-error features | 0.945 | 0.929 | 0.981 | 608 / 1,654 | 49,493,207 |

Cost model: a missed fraud costs its transaction amount; a false alert costs a flat review cost of 50 currency units (stated assumption). At its cost-optimal threshold the Random Forest catches **every** test fraud with only 25 false alerts (precision 0.985, recall 1.000), which is why its total cost is just the review bill. Logistic Regression also ranks the top 620 perfectly, but its scores compress, so its cost-optimal threshold fires 5,052 alerts at 0.326 precision.


Environment note: the table above is from the local run (scikit-learn 1.9.1). The Kaggle notebook commit of this project reproduces Random Forest at PR-AUC 1.000 and Gradient Boosting at 0.918; the small difference comes from library versions.

![Model comparison](charts/model_comparison.png)

![Precision-recall curves](charts/pr_curves.png)

## The alert-budget view

![Fraud caught vs alert budget](charts/alert_budget.png)

With Random Forest ranking, the top of the queue is pure fraud: at **100 alerts/day**, all 620 reviewed alerts across the test period are real fraud (37.5% of test fraud caught, zero analyst time wasted). At 500 alerts/day the budget covers all 1,654 test frauds. A small team with a good ranker beats a large team working an unranked queue, in this simulated world.

Feature importance agrees with the forensic story: `amountRatio` (0.331), `errorOrig` (0.239), `drained` (0.102) and `oldbalanceOrg` (0.100) dominate.

![Feature importance](charts/feature_importance.png)

## Ablation: the features are the model

Removing the engineered balance-error features drops Gradient Boosting from PR-AUC 0.986 to 0.929 and doubles its operating cost. It stays strong because the **raw** balance columns still carry the simulator's traces (a drained sender, a destination balance that never moves). A model restricted to information available *before* a transaction completes would score far lower.

## Limitations

* **Synthetic data, scripted fraud.** PaySim fraud has a deterministic bookkeeping signature; these scores will not transfer to real transaction streams. For contrast, real-world card fraud models work hard for far lower precision.
* **Post-transaction features.** Balances after the transaction are inputs, so this is an **investigation-triage** model (ranking transactions for review), not a real-time blocker.
* **Atypical test period.** The time-split test window is the simulation's low-volume, fraud-dense tail (3.2% fraud vs 0.24% in training). Direction of results is trustworthy; exact values are regime-specific.

## Run it

Kaggle: run the published notebook, [Mobile Money Fraud Detection (PaySim)](https://www.kaggle.com/code/andikapratamazaid/mobile-money-fraud-detection-paysim) (dataset `ealaxi/paysim1` attached; it locates the CSV under `/kaggle/input` automatically). Full run takes roughly 20 minutes on a CPU kernel, most of it the Random Forest fit.

Local:
```bash
pip install pandas numpy matplotlib scikit-learn
# place PS_20174392719_1491204439457_log.csv in data/
python analysis.py
```

## Files

| Path | What it is |
|---|---|
| `notebooks/paysim_fraud_detection.ipynb` | Executed notebook (Kaggle-ready) |
| `analysis.py` | Full pipeline: EDA, features, 4 model runs, charts, outputs |
| `build_notebook.py` | Builds the notebook |
| `charts/` | 7 charts used above |
| `outputs/` | Model metrics, fraud-by-type table, feature importance, summary JSON |
| `data/` | Not included (494 MB CSV); download `ealaxi/paysim1` from Kaggle |

Analysis by Andika Pratama Zaid.
