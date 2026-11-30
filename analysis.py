#!/usr/bin/env python3
"""
Mobile Money Fraud Detection - PaySim
=====================================
Dataset : ealaxi/paysim1 on Kaggle (PaySim synthetic mobile money log,
          PS_20174392719_1491204439457_log.csv, 6,362,620 transactions).
Question: with a fraud team that can only review a limited number of alerts
          per day, which model catches the most fraud inside that budget,
          and at what score threshold is the decision cheapest?

Honesty notes
-------------
* Fraud exists ONLY in TRANSFER and CASH_OUT rows. Modelling is scoped to
  those two types; including the other types (zero fraud) would inflate
  every metric.
* Train/test is a TIME split on `step` (train on the earlier period, test
  on the later one), not a random split.
* The balance-error features are extremely strong in this SYNTHETIC data.
  An ablation run without them is reported so the headline numbers do not
  look magical.
Run:  .venv/bin/python analysis.py
"""
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
CH, OUT = BASE / "charts", BASE / "outputs"
CH.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

AMBER, NAVY, GREY, RED = "#E8590C", "#1B3A5C", "#8A94A6", "#C92A2A"
plt.rcParams.update({"axes.edgecolor": "#CCCCCC", "axes.grid": True,
                     "grid.color": "#E8E8E8", "font.size": 10})

# ---------------------------------------------------------------- load
candidates = [BASE / "data" / "PS_20174392719_1491204439457_log.csv"]
candidates += list(Path("/kaggle/input").rglob("PS_*.csv")) if Path("/kaggle/input").exists() else []
src = next((p for p in candidates if p.exists()), None)
assert src is not None, "PaySim CSV not found in data/ or /kaggle/input"
print("source:", src)
t0 = time.time()
df = pd.read_csv(src, dtype={"type": "category", "nameOrig": "string",
                             "nameDest": "string"})
print(f"loaded {len(df):,} rows in {time.time()-t0:.0f}s")
S = {}
S["rows_total"] = int(len(df))
S["fraud_total"] = int(df.isFraud.sum())
S["fraud_rate_pct"] = round(100 * df.isFraud.mean(), 4)
S["step_min"], S["step_max"] = int(df.step.min()), int(df.step.max())

# ---------------------------------------------------------------- EDA
by_type = (df.groupby("type", observed=True)
             .agg(tx=("isFraud", "size"), fraud=("isFraud", "sum"),
                  amount=("amount", "sum"))
             .assign(fraud_rate_pct=lambda d: (100 * d.fraud / d.tx).round(4))
             .reset_index())
by_type.to_csv(OUT / "fraud_by_type.csv", index=False)
print(by_type.to_string(index=False))

flag = df[df.isFlaggedFraud == 1]
S["flagged_rows"] = int(len(flag))
S["flagged_true_fraud"] = int(flag.isFraud.sum())
S["flagged_precision_pct"] = round(100 * flag.isFraud.mean(), 2) if len(flag) else 0.0
S["fraud_above_200k"] = int(((df.amount > 200_000) & (df.isFraud == 1)).sum())
S["tx_above_200k"] = int((df.amount > 200_000).sum())

fig, ax = plt.subplots(figsize=(7.5, 4.2))
b = ax.bar(by_type.type.astype(str), by_type.fraud, color=[RED if f > 0 else GREY for f in by_type.fraud])
ax.bar_label(b, fmt="{:,.0f}")
ax.set_ylabel("Fraud transactions")
ax.set_title("Fraud exists only in TRANSFER and CASH_OUT")
fig.tight_layout(); fig.savefig(CH / "fraud_by_type.png", dpi=130); plt.close(fig)

df["hour"] = df.step % 24
hr = df[df.isFraud == 1].groupby("hour").size().reindex(range(24), fill_value=0)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.plot(hr.index, hr.values, color=NAVY, lw=2, marker="o", ms=3)
ax.set_xlabel("Hour of day (step mod 24)"); ax.set_ylabel("Fraud transactions")
ax.set_title("Fraud by hour of day")
fig.tight_layout(); fig.savefig(CH / "fraud_by_hour.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 3.8))
for lab, sub, c in [("Legitimate", df[df.isFraud == 0], GREY), ("Fraud", df[df.isFraud == 1], RED)]:
    ax.hist(np.log10(sub.amount.clip(lower=1)), bins=40, alpha=.55, label=lab, color=c)
ax.set_xlabel("log10(amount)"); ax.set_ylabel("Transactions")
ax.set_title("Transaction amount: fraud vs legitimate"); ax.legend()
fig.tight_layout(); fig.savefig(CH / "amount_distribution.png", dpi=130); plt.close(fig)

# ------------------------------------------------------- feature build
m = df[df.type.isin(["TRANSFER", "CASH_OUT"])].copy()
del df
m["errorOrig"] = m.newbalanceOrig + m.amount - m.oldbalanceOrg
m["errorDest"] = m.oldbalanceDest + m.amount - m.newbalanceDest
m["drained"] = ((m.newbalanceOrig == 0) & (m.oldbalanceOrg > 0)).astype(int)
m["destMerchant"] = m.nameDest.str.startswith("M").astype(int)
m["amountRatio"] = m.amount / (m.oldbalanceOrg + 1.0)
m["logAmount"] = np.log1p(m.amount)
m["isTransfer"] = (m.type == "TRANSFER").astype(int)
m["day"] = m.step // 24
FEATS = ["step", "hour", "logAmount", "amount", "oldbalanceOrg", "newbalanceOrig",
         "oldbalanceDest", "newbalanceDest", "errorOrig", "errorDest",
         "amountRatio", "drained", "destMerchant", "isTransfer"]
FEATS_NOERR = [f for f in FEATS if f not in ("errorOrig", "errorDest", "drained")]
S["model_rows"] = int(len(m))
S["model_fraud"] = int(m.isFraud.sum())

CUT = 594  # ~80% of the 743 steps: train on the past, test on the future
tr, te = m[m.step <= CUT], m[m.step > CUT]
S["cut_step"] = CUT
S["train_rows"], S["test_rows"] = int(len(tr)), int(len(te))
S["train_fraud"], S["test_fraud"] = int(tr.isFraud.sum()), int(te.isFraud.sum())
S["test_days"] = round((m.step.max() - CUT) / 24, 1)
print(f"train {len(tr):,} (fraud {tr.isFraud.sum():,}) | test {len(te):,} (fraud {te.isFraud.sum():,})")

Xtr, ytr = tr[FEATS].to_numpy(float), tr.isFraud.to_numpy(int)
Xte, yte = te[FEATS].to_numpy(float), te.isFraud.to_numpy(int)
amt_te = te.amount.to_numpy(float)

# ---------------------------------------------------------------- models
def evaluate(name, proba, feats_used):
    roc = roc_auc_score(yte, proba)
    pr = average_precision_score(yte, proba)
    # precision within a daily alert budget of 100 alerts/day
    k = int(100 * S["test_days"])
    topk = np.argsort(proba)[::-1][:k]
    prec_k = float(yte[topk].mean())
    caught = int(yte[topk].sum())
    # cost-based threshold: missed fraud costs its amount; a false alert
    # costs a flat review cost of 50 currency units (stated assumption)
    REVIEW = 50.0
    ths = np.quantile(proba, np.linspace(0.90, 0.9999, 200))
    best = None
    for th in ths:
        pred = proba >= th
        fn_cost = float(amt_te[(pred == 0) & (yte == 1)].sum())
        cost = fn_cost + REVIEW * int(((pred == 1) & (yte == 0)).sum())
        if best is None or cost < best[1]:
            best = (float(th), cost, pred)
    th, cost, pred = best
    tp = int(((pred == 1) & (yte == 1)).sum()); fp = int(((pred == 1) & (yte == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(int(yte.sum()), 1)
    row = {"model": name, "features": feats_used, "roc_auc": round(roc, 4),
           "pr_auc": round(pr, 4), f"precision_at_{k}_alerts": round(prec_k, 4),
           "fraud_caught_in_budget": caught, "best_threshold": round(th, 5),
           "precision_at_threshold": round(prec, 4), "recall_at_threshold": round(rec, 4),
           "alerts_at_threshold": tp + fp, "total_cost_at_threshold": round(cost, 0)}
    print(row)
    return row, proba

rows, curves = [], {}
scaler = StandardScaler().fit(Xtr)
lr = LogisticRegression(max_iter=1000, class_weight="balanced")
lr.fit(scaler.transform(Xtr), ytr)
r, p = evaluate("Logistic Regression", lr.predict_proba(scaler.transform(Xte))[:, 1], "all")
rows.append(r); curves[r["model"]] = p

rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                            class_weight="balanced_subsample", n_jobs=-1, random_state=42)
rf.fit(Xtr, ytr)
r, p = evaluate("Random Forest", rf.predict_proba(Xte)[:, 1], "all")
rows.append(r); curves[r["model"]] = p
imp = pd.Series(rf.feature_importances_, index=FEATS).sort_values(ascending=False)
imp.to_csv(OUT / "feature_importance_rf.csv", header=["importance"])
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.barh(imp.index[::-1], imp.values[::-1], color=NAVY)
ax.set_title("Random Forest feature importance")
fig.tight_layout(); fig.savefig(CH / "feature_importance.png", dpi=130); plt.close(fig)

hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                     max_leaf_nodes=63, random_state=42)
hgb.fit(Xtr, ytr)
r, p = evaluate("Gradient Boosting (HistGB)", hgb.predict_proba(Xte)[:, 1], "all")
rows.append(r); curves[r["model"]] = p

# ablation: gradient boosting WITHOUT the balance-error features
idx = [FEATS.index(f) for f in FEATS_NOERR]
hgb2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                      max_leaf_nodes=63, random_state=42)
hgb2.fit(Xtr[:, idx], ytr)
r, p = evaluate("Gradient Boosting, no balance-error features",
                hgb2.predict_proba(Xte[:, idx])[:, 1], "no_error")
rows.append(r); curves[r["model"]] = p

metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "model_metrics.csv", index=False)

# PR curves
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for name, proba in curves.items():
    prec, rec, _ = precision_recall_curve(yte, proba)
    ax.plot(rec, prec, lw=1.6, label=f"{name} (AP {average_precision_score(yte, proba):.3f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=8)
ax.set_title("Precision-recall curves (test period, time split)")
fig.tight_layout(); fig.savefig(CH / "pr_curves.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.bar(metrics.model, metrics.pr_auc, color=[NAVY, AMBER, RED, GREY][:len(metrics)])
ax.set_ylabel("PR-AUC (average precision)")
ax.set_title("Model comparison on PR-AUC")
plt.setp(ax.get_xticklabels(), rotation=12, ha="right", fontsize=8)
fig.tight_layout(); fig.savefig(CH / "model_comparison.png", dpi=130); plt.close(fig)

# best model by PR-AUC: fraud caught vs daily alert budget curve
best_name = metrics.sort_values("pr_auc", ascending=False).iloc[0].model
proba = curves[best_name]
order = np.argsort(proba)[::-1]
budgets = np.array([10, 25, 50, 100, 200, 500])
caught_curve = {}
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for b in budgets:
    k = int(b * S["test_days"])
    c = int(yte[order[:k]].sum())
    caught_curve[f"caught_at_{b}_alerts_per_day"] = c
    ax.scatter(b, 100 * c / max(int(yte.sum()), 1), color=RED, zorder=3)
ax.plot(budgets, [100 * caught_curve[f"caught_at_{b}_alerts_per_day"] / max(int(yte.sum()), 1) for b in budgets], color=NAVY)
ax.set_xlabel("Alert budget (alerts per day)"); ax.set_ylabel("% of test fraud caught")
ax.set_title(f"Fraud caught vs daily alert budget - {best_name}")
fig.tight_layout(); fig.savefig(CH / "alert_budget.png", dpi=130); plt.close(fig)
S.update(caught_curve)
S["best_model"] = str(best_name)
S["review_cost_assumption"] = 50.0

(OUT / "summary.json").write_text(json.dumps(S, indent=1, default=str))
print(json.dumps(S, indent=1, default=str))
print("DONE in", round(time.time() - t0), "s")
