"""Impute missing product weight/dimensions with calibrated uncertainty.

Quantile LightGBM (q10/q50/q90) on category, price, description/name length and photo count.
The point of the intervals: an estimate is *used* only when it is tight enough; otherwise the
product is flagged for a physical measurement. Evaluation masks known values and checks both
error (vs a category-median baseline) and interval coverage.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

TARGETS = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]


def product_frame(con) -> pd.DataFrame:
    df = con.execute("""
        select p.*, coalesce(round(avg(i.price), 2), 0) as price
        from raw_products p left join raw_items i using (product_id)
        group by all order by p.product_id""").df()   # fixed order: the random splits depend on it
    # integer CSV columns with blanks arrive as pandas nullable types, which LightGBM rejects
    num = [*TARGETS, "product_name_lenght", "product_description_lenght", "product_photos_qty", "price"]
    return df.astype(dict.fromkeys(num, "float64"))


def _X(df: pd.DataFrame, cats: list[str]) -> pd.DataFrame:
    X = pd.DataFrame({
        "cat": pd.Categorical(df["product_category_name"].fillna("unknown"), categories=cats),
        "price": df["price"].fillna(0).astype(float),
        "name_len": df["product_name_lenght"].astype(float),
        "desc_len": df["product_description_lenght"].astype(float),
        "photos": df["product_photos_qty"].astype(float)})
    return X


@dataclass
class DimImputer:
    """Point estimate = the better (on a calibration split) of category-median and LightGBM;
    interval = split-conformal on log residuals, so the nominal coverage is honest by construction
    (assuming calibration and new products are exchangeable)."""
    models: dict
    cats: list
    medians: dict
    chosen: dict
    conf_q: dict
    rel_width_max: float = 1.0
    coverage: float = 0.8

    @classmethod
    def fit(cls, df: pd.DataFrame, seed: int = 0, rel_width_max: float = 1.0,
            coverage: float = 0.8) -> DimImputer:
        cats = sorted(df["product_category_name"].fillna("unknown").unique())
        rng = np.random.default_rng(seed)
        models, med, chosen, conf = {}, {}, {}, {}
        for t in TARGETS:
            known = df[df[t].notna() & (df[t] > 0)].copy()
            if len(known) < 40:
                raise ValueError(f"only {len(known)} known values for {t}; cannot fit")
            idx = rng.permutation(len(known))
            n_cal = max(20, int(0.3 * len(known)))
            cal, fit = known.iloc[idx[:n_cal]], known.iloc[idx[n_cal:]]
            gmed = float(np.log(fit[t]).median())
            lmed = np.log(fit[t]).groupby(fit["product_category_name"].fillna("unknown")).median().to_dict()
            m = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.05, num_leaves=6, min_child_samples=15,
                                  random_state=seed, verbose=-1, n_jobs=2)
            m.fit(_X(fit, cats), np.log(fit[t].values))

            def pred_med(d, lmed=lmed, gmed=gmed):
                return d["product_category_name"].fillna("unknown").map(lmed).fillna(gmed).values

            def pred_gbm(d, m=m):
                return m.predict(_X(d, cats))

            ycal = np.log(cal[t].values)
            err = {"category_median": np.mean(np.abs(pred_med(cal) - ycal)),
                   "lightgbm": np.mean(np.abs(pred_gbm(cal) - ycal))}
            pick = min(err, key=err.get)
            chosen[t] = {"model": pick, "cal_mae_log": {k: float(v) for k, v in err.items()}}
            f = pred_med if pick == "category_median" else pred_gbm
            res = np.abs(f(cal) - ycal)
            k = int(np.ceil((len(res) + 1) * coverage)) - 1
            conf[t] = float(np.sort(res)[min(k, len(res) - 1)])
            med[t] = (lmed, gmed)
            models[t] = m
        return cls(models, cats, med, chosen, conf, rel_width_max, coverage)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        X = _X(df, self.cats)
        for t in TARGETS:
            lmed, gmed = self.med_for(t)
            if self.chosen[t]["model"] == "category_median":
                lm = df["product_category_name"].fillna("unknown").map(lmed).fillna(gmed).values
            else:
                lm = self.models[t].predict(X)
            q = self.conf_q[t]
            est, lo, hi = np.exp(lm), np.exp(lm - q), np.exp(lm + q)
            out[t + "_est"], out[t + "_lo"], out[t + "_hi"] = est, lo, hi
            out[t + "_rel_width"] = (hi - lo) / np.maximum(est, 1e-9)
        out["usable"] = np.maximum.reduce([out[t + "_rel_width"] for t in TARGETS]) <= self.rel_width_max
        return out

    def med_for(self, t):
        return self.medians[t]


def evaluate(df: pd.DataFrame, seed: int = 0, test_frac: float = 0.25) -> dict:
    """Mask a random quarter of the *known* products, fit on the rest, score on the masked ones."""
    known = df.dropna(subset=TARGETS)
    known = known[(known[TARGETS] > 0).all(axis=1)]
    rng = np.random.default_rng(seed)
    test_idx = rng.choice(known.index, int(len(known) * test_frac), replace=False)
    train, test = df.drop(index=test_idx), known.loc[test_idx]
    imp = DimImputer.fit(train, seed)
    pred = imp.predict(test)
    res = {"n_test": len(test), "targets": {}}
    for t in TARGETS:
        y = test[t].values
        mae = float(np.mean(np.abs(pred[t + "_est"].values - y)))
        lmed, gmed = imp.medians[t]
        base = np.exp(test["product_category_name"].fillna("unknown").map(lmed).fillna(gmed))
        mae_b = float(np.mean(np.abs(base.values - y)))
        cover = float(np.mean((y >= pred[t + "_lo"].values) & (y <= pred[t + "_hi"].values)))
        res["targets"][t] = {"chosen": imp.chosen[t]["model"], "mae": mae, "mae_category_median": mae_b, "coverage_80": cover,
                             "median_rel_width": float(pred[t + "_rel_width"].median())}
    res["usable_fraction"] = float(pred["usable"].mean())
    return res
