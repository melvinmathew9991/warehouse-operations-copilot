"""SYNTHETIC data with the real Olist file layout and column names (including Olist's own
'lenght' typos). Lets tests, CI and the demo run offline. It is not Olist data and results on it
say nothing about the real dataset.

Real Olist tables used: olist_orders_dataset, olist_order_items_dataset, olist_products_dataset,
olist_sellers_dataset, olist_customers_dataset, product_category_name_translation.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

STATES = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "PE"]
# distance rank between state groups drives synthetic delivery time
STATE_POS = {s: i for i, s in enumerate(STATES)}
CATS = {  # category: (weight g, length, height, width, price)
    "cama_mesa_banho": (1500, 30, 15, 25, 90), "informatica_acessorios": (600, 25, 8, 18, 140),
    "esporte_lazer": (1800, 40, 20, 30, 110), "moveis_decoracao": (4500, 60, 30, 40, 160),
    "beleza_saude": (400, 18, 8, 12, 70), "brinquedos": (900, 30, 15, 22, 80),
    "eletronicos": (350, 20, 6, 14, 120), "utilidades_domesticas": (1100, 28, 14, 22, 75),
}
AS_OF = pd.Timestamp("2018-08-01")


def _id(prefix: str, i: int) -> str:
    return hashlib.md5(f"{prefix}{i}".encode()).hexdigest()


def make_fixture(out: Path, n_orders: int = 4000, n_products: int = 500, seed: int = 11,
                 missing_dim_frac: float = 0.12) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cats = list(CATS)
    prod = []
    for i in range(n_products):
        c = cats[i % len(cats)]
        w, ln, h, wd, pr = CATS[c]
        f = rng.lognormal(0, 0.35)
        prod.append({"product_id": _id("p", i), "product_category_name": c,
                     "product_name_lenght": int(rng.integers(20, 60)),
                     "product_description_lenght": int(rng.integers(100, 1500)),
                     "product_photos_qty": int(rng.integers(1, 6)),
                     "product_weight_g": round(w * f, 0), "product_length_cm": round(ln * f ** .4, 0),
                     "product_height_cm": round(h * f ** .4, 0), "product_width_cm": round(wd * f ** .4, 0),
                     "_price": pr * rng.lognormal(0, 0.4)})
    prod = pd.DataFrame(prod)
    miss = rng.random(n_products) < missing_dim_frac
    dim_cols = ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    prod.loc[miss, dim_cols] = np.nan
    n_sell = 60
    sellers = pd.DataFrame({"seller_id": [_id("s", i) for i in range(n_sell)],
                            "seller_zip_code_prefix": rng.integers(1000, 99999, n_sell),
                            "seller_city": "city", "seller_state": rng.choice(STATES, n_sell, p=[.45, .1, .1, .08, .08, .07, .07, .05])})
    n_cust = n_orders
    customers = pd.DataFrame({"customer_id": [_id("c", i) for i in range(n_cust)],
                              "customer_unique_id": [_id("u", i) for i in range(n_cust)],
                              "customer_zip_code_prefix": rng.integers(1000, 99999, n_cust),
                              "customer_city": "city", "customer_state": rng.choice(STATES, n_cust)})
    start = pd.Timestamp("2017-01-01")
    span = (AS_OF - start).days
    purchase = start + pd.to_timedelta(rng.integers(0, span, n_orders), unit="D") \
        + pd.to_timedelta(rng.integers(0, 86400, n_orders), unit="s")
    orders, items = [], []
    for i in range(n_orders):
        n_it = int(rng.choice([1, 1, 1, 2, 3]))
        pidx = rng.integers(0, n_products, n_it)
        sid = sellers.iloc[int(rng.integers(0, n_sell))]
        cs = customers.iloc[i]["customer_state"]
        # true weight used for the synthetic generator (even where the dataset hides it)
        true_w = float(sum(CATS[prod.iloc[j]["product_category_name"]][0] for j in pidx))
        dist = abs(STATE_POS[sid["seller_state"]] - STATE_POS[cs])
        base_days = 4 + 2.2 * dist + 0.0012 * true_w
        est_days = base_days * 1.35 + 6
        seas = 4.0 if purchase[i].month in (11, 12) else 0.0
        actual = base_days + rng.gamma(2.0, 2.2) + seas + (3 if rng.random() < 0.06 else 0)
        appr = purchase[i] + pd.Timedelta(hours=float(rng.integers(1, 20)))
        carrier = appr + pd.Timedelta(days=float(rng.integers(1, 4)))
        deliv = purchase[i] + pd.Timedelta(days=float(actual))
        estd = purchase[i] + pd.Timedelta(days=float(est_days))
        status = "delivered"
        if deliv > AS_OF:
            status, deliv = ("shipped" if carrier <= AS_OF else "processing"), pd.NaT
            if status == "processing":
                carrier = pd.NaT
        elif rng.random() < 0.01:
            status, deliv = "canceled", pd.NaT
        oid = _id("o", i)
        orders.append({"order_id": oid, "customer_id": customers.iloc[i]["customer_id"],
                       "order_status": status, "order_purchase_timestamp": purchase[i],
                       "order_approved_at": appr, "order_delivered_carrier_date": carrier,
                       "order_delivered_customer_date": deliv, "order_estimated_delivery_date": estd})
        for k, j in enumerate(pidx, 1):
            items.append({"order_id": oid, "order_item_id": k, "product_id": prod.iloc[j]["product_id"],
                          "seller_id": sid["seller_id"], "shipping_limit_date": carrier,
                          "price": round(float(prod.iloc[j]["_price"]), 2),
                          "freight_value": round(8 + 0.004 * true_w + 1.5 * dist + rng.normal(0, 2), 2)})
    prod.drop(columns="_price").to_csv(out / "olist_products_dataset.csv", index=False)
    sellers.to_csv(out / "olist_sellers_dataset.csv", index=False)
    customers.to_csv(out / "olist_customers_dataset.csv", index=False)
    pd.DataFrame(orders).to_csv(out / "olist_orders_dataset.csv", index=False)
    pd.DataFrame(items).to_csv(out / "olist_order_items_dataset.csv", index=False)
    return out
