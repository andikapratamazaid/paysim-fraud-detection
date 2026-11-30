#!/usr/bin/env python3
"""Build notebooks/paysim_fraud_detection.ipynb (self-contained)."""
import nbformat as nbf
from pathlib import Path

BASE = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
md = lambda t: nbf.v4.new_markdown_cell(t)
co = lambda t: nbf.v4.new_code_cell(t)

nb.cells = [
md("""# Mobile Money Fraud Detection - PaySim

**Data.** PaySim (`ealaxi/paysim1` on Kaggle) is a synthetic mobile-money transaction log modelled on real East-African mobile money behaviour: **6,362,620 transactions** over 744 hourly steps, of which **8,213 (0.129%) are fraud**.

**Business question.** A fraud team can only review a limited number of alerts per day. Which model catches the most fraud *inside that alert budget*, and at what score threshold is the decision cheapest?

**Scope and honesty notes (read first).**
* Fraud exists **only** in `TRANSFER` and `CASH_OUT` rows, so modelling is scoped to those 2,770,409 transactions. Including the zero-fraud types would inflate every metric.
* Train/test is a **time split** (train steps 1-594, test steps 595-743), not a random split.
* The balance columns are **post-transaction** values and the simulator leaves deterministic balance traces on fraud. Scores here are therefore close to perfect and describe an **investigation-triage** model (ranking yesterday's transactions for review), not a real-time blocker, and not real-world fraud difficulty. An ablation without the engineered balance-error features is reported in section 5."""),

co("""import warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score)
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
plt.rcParams.update({"axes.grid": True, "grid.color": "#E8E8E8", "font.size": 10})
NAVY, AMBER, GREY, RED = "#1B3A5C", "#E8590C", "#8A94A6", "#C92A2A"

cands = list(Path("/kaggle/input").rglob("PS_*.csv")) if Path("/kaggle/input").exists() else []
cands += [Path("../data/PS_20174392719_1491204439457_log.csv"),
          Path("data/PS_20174392719_1491204439457_log.csv")]
src = next(p for p in cands if p.exists())
df = pd.read_csv(src, dtype={"type": "category", "nameOrig": "string", "nameDest": "string"})
print(src.name, "->", f"{len(df):,} rows, {df.isFraud.sum():,} fraud ({100*df.isFraud.mean():.3f}%)")"""),

md("""## 1. Fraud lives in two transaction types

`PAYMENT`, `CASH_IN` and `DEBIT` contain **zero** fraud. The simulator's own rule flag (`isFlaggedFraud`, meant to mark transfers above 200,000) fires only **16 times in 6.36 million transactions**. All 16 are truly fraud, but that is 0.2% of all fraud, while 1,673,570 legitimate-looking transactions also exceed 200,000 and 5,471 frauds sit above that line unflagged. A learned ranking is needed."""),

co("""by_type = (df.groupby("type", observed=True)
             .agg(tx=("isFraud", "size"), fraud=("isFraud", "sum"))
             .assign(fraud_rate_pct=lambda d: (100 * d.fraud / d.tx).round(4)))
print(by_type)
flag = df[df.isFlaggedFraud == 1]
print(f"isFlaggedFraud: {len(flag)} rows, {flag.isFraud.sum()} truly fraud, "
      f"of {df.isFraud.sum()} total fraud")

fig, ax = plt.subplots(figsize=(7.5, 4.2))
b = ax.bar(by_type.index.astype(str), by_type.fraud,
           color=[RED if f > 0 else GREY for f in by_type.fraud])
ax.bar_label(b, fmt="{:,.0f}"); ax.set_ylabel("Fraud transactions")
ax.set_title("Fraud exists only in TRANSFER and CASH_OUT")
fig.tight_layout(); plt.show()

df["hour"] = df.step % 24
hr = df[df.isFraud == 1].groupby("hour").size().reindex(range(24), fill_value=0)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.plot(hr.index, hr.values, color=NAVY, lw=2, marker="o", ms=3)
ax.set_xlabel("Hour of day (step mod 24)"); ax.set_ylabel("Fraud transactions")
ax.set_title("Fraud by hour of day"); fig.tight_layout(); plt.show()"""),

md("""## 2. Features: the balance trail

PaySim fraud follows a script: money is transferred into a mule account and cashed out, and the recorded balances do not add up. The engineered features expose that trail:

* `errorOrig = newbalanceOrig + amount - oldbalanceOrg` (should be 0 for clean bookkeeping)
* `errorDest = oldbalanceDest + amount - newbalanceDest`
* `drained`: sender balance ends at exactly 0
* `amountRatio = amount / (oldbalanceOrg + 1)`, `logAmount`, hour of day, merchant destination flag, transaction type."""),

co("""m = df[df.type.isin(["TRANSFER", "CASH_OUT"])].copy()
del df
m["errorOrig"] = m.newbalanceOrig + m.amount - m.oldbalanceOrg
m["errorDest"] = m.oldbalanceDest + m.amount - m.newbalanceDest
m["drained"] = ((m.newbalanceOrig == 0) & (m.oldbalanceOrg > 0)).astype(int)
m["destMerchant"] = m.nameDest.str.startswith("M").astype(int)
m["amountRatio"] = m.amount / (m.oldbalanceOrg + 1.0)
m["logAmount"] = np.log1p(m.amount)
m["isTransfer"] = (m.type == "TRANSFER").astype(int)
FEATS = ["step", "hour", "logAmount", "amount", "oldbalanceOrg", "newbalanceOrig",
         "oldbalanceDest", "newbalanceDest", "errorOrig", "errorDest",
         "amountRatio", "drained", "destMerchant", "isTransfer"]
FEATS_NOERR = [f for f in FEATS if f not in ("errorOrig", "errorDest", "drained")]

CUT = 594
tr, te = m[m.step <= CUT], m[m.step > CUT]
print(f"train {len(tr):,} rows ({tr.isFraud.sum():,} fraud, {100*tr.isFraud.mean():.2f}%)")
print(f"test  {len(te):,} rows ({te.isFraud.sum():,} fraud, {100*te.isFraud.mean():.2f}%)")
print("Note: the simulation tail is low-volume but fraud-dense; the test period is")
print("the last ~6.2 days (steps 595-743). Metrics below describe that regime.")
Xtr, ytr = tr[FEATS].to_numpy(float), tr.isFraud.to_numpy(int)
Xte, yte = te[FEATS].to_numpy(float), te.isFraud.to_numpy(int)
amt_te = te.amount.to_numpy(float)
TEST_DAYS = (m.step.max() - CUT) / 24"""),

md("""## 3. Models and an operations-first evaluation

Three models (Logistic Regression baseline, Random Forest, Histogram Gradient Boosting) are compared on:

* **PR-AUC** (average precision): the right headline metric at a 0.13% fraud rate; accuracy would be meaningless.
* **Precision within an alert budget** of 100 alerts/day: of the top-ranked alerts a team can actually review, how many are fraud, and how much fraud do they catch?
* **Cost at the best threshold**: missed fraud costs its transaction amount; a false alert costs a flat review cost of 50 currency units (stated assumption)."""),

co("""def evaluate(name, proba):
    k = int(100 * TEST_DAYS)
    topk = np.argsort(proba)[::-1][:k]
    REVIEW = 50.0
    best = None
    for th in np.quantile(proba, np.linspace(0.90, 0.9999, 200)):
        pred = proba >= th
        cost = float(amt_te[(pred == 0) & (yte == 1)].sum()) + REVIEW * int(((pred == 1) & (yte == 0)).sum())
        if best is None or cost < best[1]:
            best = (float(th), cost, pred)
    th, cost, pred = best
    tp = int(((pred == 1) & (yte == 1)).sum()); fp = int(((pred == 1) & (yte == 0)).sum())
    row = {"model": name, "roc_auc": round(roc_auc_score(yte, proba), 4),
           "pr_auc": round(average_precision_score(yte, proba), 4),
           f"precision_at_{k}_alerts": round(float(yte[topk].mean()), 4),
           "fraud_caught_in_budget": int(yte[topk].sum()),
           "precision_at_cost_threshold": round(tp / max(tp + fp, 1), 4),
           "recall_at_cost_threshold": round(tp / max(int(yte.sum()), 1), 4),
           "total_cost": round(cost, 0)}
    print(row)
    return row, proba

rows, curves = [], {}
scaler = StandardScaler().fit(Xtr)
lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(scaler.transform(Xtr), ytr)
r, p = evaluate("Logistic Regression", lr.predict_proba(scaler.transform(Xte))[:, 1]); rows.append(r); curves[r["model"]] = p

rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                            class_weight="balanced_subsample", n_jobs=-1, random_state=42).fit(Xtr, ytr)
r, p = evaluate("Random Forest", rf.predict_proba(Xte)[:, 1]); rows.append(r); curves[r["model"]] = p

hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                     random_state=42).fit(Xtr, ytr)
r, p = evaluate("Gradient Boosting (HistGB)", hgb.predict_proba(Xte)[:, 1]); rows.append(r); curves[r["model"]] = p

pd.DataFrame(rows)"""),

co("""imp = pd.Series(rf.feature_importances_, index=FEATS).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.barh(imp.index[::-1], imp.values[::-1], color=NAVY)
ax.set_title("Random Forest feature importance"); fig.tight_layout(); plt.show()

fig, ax = plt.subplots(figsize=(7.5, 4.6))
for name, proba in curves.items():
    prec, rec, _ = precision_recall_curve(yte, proba)
    ax.plot(rec, prec, lw=1.6, label=f"{name} (AP {average_precision_score(yte, proba):.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=8)
ax.set_title("Precision-recall curves (test period, time split)")
fig.tight_layout(); plt.show()"""),

md("""## 4. Fraud caught vs the daily alert budget

With the best model (Random Forest), the top of the ranking is essentially pure fraud: at **100 alerts/day** (620 alerts over the 6.2 test days) **every single alert is a real fraud**, catching 620 of 1,654 test frauds (37.5%). At 500 alerts/day the budget covers all test fraud. The operational conclusion: in this simulated world a small review team with a good ranker outperforms a large team working an unranked queue."""),

co("""proba = curves["Random Forest"]; order = np.argsort(proba)[::-1]
budgets = np.array([10, 25, 50, 100, 200, 500])
caught = [int(yte[order[:int(b * TEST_DAYS)]].sum()) for b in budgets]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(budgets, [100 * c / yte.sum() for c in caught], color=NAVY, marker="o")
for b, c in zip(budgets, caught):
    ax.annotate(f"{c:,}", (b, 100 * c / yte.sum()), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
ax.set_xlabel("Alert budget (alerts per day)"); ax.set_ylabel("% of test fraud caught")
ax.set_title("Fraud caught vs daily alert budget - Random Forest")
fig.tight_layout(); plt.show()"""),

md("""## 5. Ablation: remove the engineered balance-error features

Dropping `errorOrig`, `errorDest` and `drained` lowers Gradient Boosting from PR-AUC 0.986 to **0.929** and raises its cost at the best threshold from 24.2M to 49.5M currency units. The model stays strong because the *raw* balance columns still carry the simulator's traces (a drained sender, a destination balance that never moves). A model restricted to information available **before** a transaction completes would score far lower; that is the correct mental model for real deployments, where fraud has no deterministic bookkeeping signature."""),

co("""idx = [FEATS.index(f) for f in FEATS_NOERR]
hgb2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                      random_state=42).fit(Xtr[:, idx], ytr)
r, p = evaluate("Gradient Boosting, no balance-error features",
                hgb2.predict_proba(Xte[:, idx])[:, 1]); rows.append(r)
pd.DataFrame(rows)"""),

md("""## 6. Conclusions and limitations

* **Random Forest ranks PaySim fraud almost perfectly** (PR-AUC 1.000, ROC-AUC 1.000 on the time-split test period) and needs only 25 false alerts at its cost-optimal threshold to catch every test fraud. Gradient Boosting is close behind (PR-AUC 0.986); Logistic Regression trails (0.921) and is far more expensive operationally (total cost 35.0M vs 1,250 currency units under the stated cost assumptions).
* **The features do the work:** `amountRatio`, `errorOrig`, `drained` and the raw origin balances dominate importance. Fraud detection here is mostly bookkeeping forensics.
* **The built-in rule is a cautionary tale:** `isFlaggedFraud` catches 16 of 8,213 frauds.
* **Limitations.** PaySim is synthetic and its fraud follows a fixed script with deterministic balance artefacts; these scores **will not transfer** to real transaction streams. The test period is the simulation's low-volume, fraud-dense tail (51,286 transactions, 3.2% fraud) rather than a typical week (train fraud rate 0.24%). Balance features are post-transaction, so the model fits investigation triage, not real-time blocking. Treat the project as a clean demonstration of evaluation practice (time split, PR-AUC, alert budgets, cost thresholds, ablation) on a well-understood simulator.

**Data:** Kaggle `ealaxi/paysim1` · Full pipeline, charts and outputs also in the GitHub repository."""),
]

out = BASE / "notebooks" / "paysim_fraud_detection.ipynb"
nbf.write(nb, out)
print("written", out)
