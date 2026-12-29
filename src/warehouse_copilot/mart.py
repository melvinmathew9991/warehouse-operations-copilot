"""Load the Olist CSVs into DuckDB and build one-row-per-order mart tables."""
from __future__ import annotations

from pathlib import Path

import duckdb

FILES = {
    "orders": "olist_orders_dataset.csv", "items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv", "sellers": "olist_sellers_dataset.csv",
    "customers": "olist_customers_dataset.csv",
}
REQUIRED = {
    "orders": {"order_id", "customer_id", "order_status", "order_purchase_timestamp",
               "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"},
    "items": {"order_id", "product_id", "seller_id", "price", "freight_value"},
    "products": {"product_id", "product_category_name", "product_weight_g", "product_length_cm",
                 "product_height_cm", "product_width_cm", "product_name_lenght",
                 "product_description_lenght", "product_photos_qty"},
    "sellers": {"seller_id", "seller_state"},
    "customers": {"customer_id", "customer_state"},
}
# not yet delivered and not cancelled/unavailable: these can still be late, and can be expedited
OPEN_STATUSES = ("approved", "invoiced", "processing", "shipped")


class DataError(ValueError):
    pass


def _rewind(con, as_of: str) -> None:
    """Rewrite the raw tables to what was known at `as_of`: later orders vanish, later events are
    blanked, and status is re-derived from the remaining timestamps. Olist has no cancellation date,
    so cancelled/unavailable orders keep that final status: the one piece of hindsight left in."""
    con.execute("""delete from raw_items where order_id in (select order_id from raw_orders
                   where cast(order_purchase_timestamp as timestamp) > cast(? as timestamp))""", [as_of])
    con.execute("""delete from raw_orders
                   where cast(order_purchase_timestamp as timestamp) > cast(? as timestamp)""", [as_of])
    con.execute("""
    create or replace table raw_orders as
    with t as (select *, cast($d as timestamp) as d,
                      cast(order_approved_at as timestamp) as appr,
                      cast(order_delivered_carrier_date as timestamp) as carr,
                      cast(order_delivered_customer_date as timestamp) as deliv from raw_orders)
    select * exclude (d, appr, carr, deliv) replace (
        case when order_status in ('canceled', 'unavailable') then order_status
             when order_status = 'delivered' and (deliv is null or deliv <= d) then 'delivered'
             when carr <= d then 'shipped'
             when appr <= d then case when order_status in ('delivered', 'shipped') then 'processing'
                                      else order_status end
             else 'created' end as order_status,
        case when appr <= d then appr end as order_approved_at,
        case when carr <= d then carr end as order_delivered_carrier_date,
        case when deliv <= d then deliv end as order_delivered_customer_date)
    from t""", {"d": as_of})


def build_mart(raw_dir: Path, db_path: str | Path = ":memory:", as_of: str | None = None):
    """as_of is "today". Default: the last purchase or delivery in the data, which is when the order
    statuses were true. Giving a date replays the data as it looked then (see _rewind)."""
    raw = Path(raw_dir)
    con = duckdb.connect(str(db_path))
    for t, f in FILES.items():
        p = raw / f
        if not p.exists():
            raise DataError(f"missing {p}")
        con.execute(f"create or replace table raw_{t} as select * from read_csv_auto('{p.as_posix()}', header=true)")
        cols = {r[0] for r in con.execute(f"describe raw_{t}").fetchall()}
        miss = REQUIRED[t] - cols
        if miss:
            raise DataError(f"{f} lacks columns {sorted(miss)}")
    if as_of is not None:
        _rewind(con, as_of)
    con.execute("""create or replace table meta as select coalesce(cast(? as timestamp),
        (select greatest(max(cast(order_purchase_timestamp as timestamp)),
                         max(cast(order_delivered_customer_date as timestamp))) from raw_orders)) as as_of""", [as_of])
    con.execute("""
    create or replace table mart_orders as
    with it as (
      select i.order_id,
             count(*) as n_items, round(sum(i.price), 2) as price, round(sum(i.freight_value), 2) as freight,
             min(i.seller_id) as seller_id,
             sum(p.product_weight_g) as weight_g_known,
             count(*) filter (where p.product_weight_g is null) as n_items_missing_dims,
             any_value(p.product_category_name) as category
      from raw_items i left join raw_products p using (product_id) group by 1)
    select o.order_id, o.order_status,
           cast(o.order_purchase_timestamp as timestamp) as purchased_at,
           cast(o.order_estimated_delivery_date as timestamp) as estimated_at,
           cast(o.order_delivered_customer_date as timestamp) as delivered_at,
           it.n_items, it.price, it.freight, it.weight_g_known, it.n_items_missing_dims, it.category,
           s.seller_state, c.customer_state,
           (s.seller_state = c.customer_state) as same_state,
           date_diff('day', cast(o.order_purchase_timestamp as timestamp),
                            cast(o.order_estimated_delivery_date as timestamp)) as promised_days,
           case when o.order_delivered_customer_date is not null
                then date_diff('day', cast(o.order_estimated_delivery_date as timestamp),
                                      cast(o.order_delivered_customer_date as timestamp)) end as delay_days,
           case when o.order_delivered_customer_date is not null
                -- by calendar day: Olist stores the promised date as midnight, and arriving that day is on time
                then cast(o.order_delivered_customer_date as date) > cast(o.order_estimated_delivery_date as date) end as is_late
    from raw_orders o join it using (order_id)
    left join raw_sellers s using (seller_id)
    left join raw_customers c on c.customer_id = o.customer_id
    """)
    con.execute("create table if not exists actions (order_id varchar, action varchar, reason varchar, "
                "approved_by varchar, created_at timestamp default current_timestamp)")
    return con
