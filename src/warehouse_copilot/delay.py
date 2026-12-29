"""Late-delivery risk model. Features exist at *ship time* only (no delivery outcome leaks in);
temporal split by purchase date; compared with two simple baselines."""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# all 27 Brazilian federative units; a state missing here would reach the model as "unknown"
STATES_ORDER = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "PE", "AC", "AL", "AM", "AP", "CE", "DF",
                "ES", "GO", "MA", "MS", "MT", "PA", "PB", "PI", "RN", "RO", "RR", "SE", "TO"]
FEATS = ["price", "freight", "weight_kg", "n_items", "same_state", "promised_days", "month",
         "seller_code", "customer_code", "freight_per_kg"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["price"] = df["price"].astype(float)
    X["freight"] = df["freight"].astype(float)
    X["weight_kg"] = df["weight_g_known"].astype(float) / 1000.0   # NaN where dims are missing
    X["n_items"] = df["n_items"].astype(float)
    X["same_state"] = df["same_state"].astype(float)
    X["promised_days"] = df["promised_days"].astype(float)
    X["month"] = pd.to_datetime(df["purchased_at"]).dt.month.astype(float)
    X["seller_code"] = df["seller_state"].map({s: i for i, s in enumerate(STATES_ORDER)}).astype(float)
    X["customer_code"] = df["customer_state"].map({s: i for i, s in enumerate(STATES_ORDER)}).astype(float)
    X["freight_per_kg"] = X["freight"] / X["weight_kg"].clip(lower=0.1)
    return X[FEATS]


@dataclass
class DelayModel:
    """Uses the LightGBM model only if it beat both baselines on the temporal holdout; otherwise
    falls back to the better baseline. The choice is recorded in `source`."""
    model: lgb.LGBMClassifier
    pair_rate: dict
    prior: float
    use_model: bool = True
    promise_rate: tuple | None = None    # set only when the promised-time baseline is the fallback

    @property
    def source(self) -> str:
        if self.use_model:
            return "lightgbm"
        return "state_pair_baseline" if self.promise_rate is None else "promised_days_baseline"

    def risk(self, df: pd.DataFrame) -> np.ndarray:
        if self.use_model:
            return self.model.predict_proba(make_features(df))[:, 1]
        if self.promise_rate is not None:
            return promise_risk(self.promise_rate, df)
        return np.array([self.pair_rate.get((a, b), self.prior)
                         for a, b in zip(df["seller_state"], df["customer_state"], strict=True)])


def fit_promise(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Late rate per decile of promised delivery days: (bin edges, rate per bin)."""
    x, y = df["promised_days"].astype(float).values, df["is_late"].astype(int).values
    edges = np.unique(np.quantile(x, np.linspace(0.1, 0.9, 9)))
    edges = edges[edges > x.min()]           # no empty first bin when many orders share the minimum
    b = np.searchsorted(edges, x, side="right")
    return edges, np.array([y[b == i].mean() if (b == i).any() else y.mean() for i in range(len(edges) + 1)])


def promise_risk(fitted: tuple[np.ndarray, np.ndarray], df: pd.DataFrame) -> np.ndarray:
    edges, rates = fitted
    return rates[np.searchsorted(edges, df["promised_days"].astype(float).values, side="right")]


def fit_and_evaluate(df: pd.DataFrame, holdout_frac: float = 0.25, seed: int = 0):
    d = df[df["is_late"].notna()].sort_values("purchased_at", kind="stable")
    cut = int(len(d) * (1 - holdout_frac))
    tr, te = d.iloc[:cut], d.iloc[cut:]
    y_tr, y_te = tr["is_late"].astype(int).values, te["is_late"].astype(int).values
    if len(set(y_tr)) < 2 or len(set(y_te)) < 2:
        raise ValueError("need both late and on-time orders in train and holdout")
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=seed,
                           verbose=-1, n_jobs=2)
    m.fit(make_features(tr), y_tr)
    p = m.predict_proba(make_features(te))[:, 1]
    # baseline 1: late rate of the same seller->customer state pair in train
    pair = tr.groupby(["seller_state", "customer_state"])["is_late"].mean()
    base = te.apply(lambda r: pair.get((r["seller_state"], r["customer_state"]), y_tr.mean()), axis=1).values
    # baseline 2: late rate by promised delivery time alone
    base_p = promise_risk(fit_promise(tr), te)
    res = {"n_train": len(tr), "n_holdout": len(te), "late_rate_holdout": float(y_te.mean()),
           "auc_model": float(roc_auc_score(y_te, p)), "auc_state_pair_baseline": float(roc_auc_score(y_te, base)),
           "auc_promised_days_baseline": float(roc_auc_score(y_te, base_p)),
           # reference only: a fixed rule gives a ranking, not a probability, so it is never deployed
           "auc_shortest_promise_first": float(roc_auc_score(y_te, -te["promised_days"].astype(float))),
           "holdout_starts": str(te["purchased_at"].min())}
    auc_pair, auc_promise = res["auc_state_pair_baseline"], res["auc_promised_days_baseline"]
    res["model_beats_baseline"] = res["auc_model"] > max(auc_pair, auc_promise)
    full = lgb.LGBMClassifier(**m.get_params())
    full.fit(make_features(d), d["is_late"].astype(int).values)
    pr = d.groupby(["seller_state", "customer_state"])["is_late"].mean()
    pair_all = {k: float(v) for k, v in pr.items()}
    dm = DelayModel(full, pair_all, float(d["is_late"].astype(int).mean()),
                    use_model=res["model_beats_baseline"],
                    promise_rate=fit_promise(d) if auc_promise > auc_pair else None)
    res["deployed_source"] = dm.source
    return dm, res
