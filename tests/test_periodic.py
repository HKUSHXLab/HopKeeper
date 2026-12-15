"""Period aggregates: planning and cutoff-safe SQL."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hopkeeper.directed_plan import plan_directed
from hopkeeper.expr import Col, PeriodAgg
from hopkeeper.periodic import build_period_sql, unwrap_period_root
from hopkeeper.schema import SchemaBundle, TableSchema


def _bundle() -> SchemaBundle:
    # users <- orders (timed) ; __target__ <- users
    return SchemaBundle(
        tables={
            "__target__": TableSchema(
                "__target__",
                {"date": "datetime", "uid": "id"},
                time_col="date",
            ),
            "users": TableSchema(
                "users",
                {"uid": "id", "age": "numeric"},
                pkey="uid",
            ),
            "orders": TableSchema(
                "orders",
                {
                    "oid": "id",
                    "uid": "id",
                    "qty": "numeric",
                    "ts": "datetime",
                },
                pkey="oid",
                fkeys={"uid": "users"},
                time_col="ts",
            ),
        },
        entity_table="users",
        entity_pk="uid",
        target_entity_fk="uid",
    )


def test_period_agg_planned_alongside_mean():
    b = _bundle()
    planned = plan_directed(
        b, agg_hop=2, max_nest=2, aggregators=("mean", "count"), periodic=True, periods=("week",)
    )
    names = {p.name for p in planned}
    assert any("MEAN(orders[uid].qty)" in n for n in names)
    period_names = [n for n in names if "WEEK_MEAN" in n and "qty" in n]
    assert period_names, names
    # Direct onto target: users[uid].MEAN_WEEK_MEAN(orders[uid].qty)
    assert any(
        n.startswith("users[uid].") and "MEAN_WEEK_MEAN(orders[uid].qty)" in n
        for n in period_names
    )


def test_period_not_planned_without_flag():
    b = _bundle()
    planned = plan_directed(
        b, agg_hop=2, max_nest=2, aggregators=("mean",), periodic=False
    )
    assert not any(unwrap_period_root(p.expr) for p in planned)


def test_period_sql_excludes_current_bucket():
    import duckdb

    # Two prior weeks + current week for cutoff 2020-01-15 (Wed).
    # week trunc Monday: Dec 30, Jan 6, Jan 13.
    orders = pd.DataFrame(
        {
            "oid": [1, 2, 3, 4],
            "uid": [1, 1, 1, 1],
            "qty": [10.0, 20.0, 30.0, 999.0],
            "ts": pd.to_datetime(
                ["2020-01-01", "2020-01-08", "2020-01-14", "2020-01-20"]
            ),
        }
    )
    users = pd.DataFrame({"uid": [1], "age": [30.0]})
    target = pd.DataFrame(
        {
            "__target_index__": [0],
            "uid": [1],
            "date": pd.to_datetime(["2020-01-15"]),
        }
    )
    con = duckdb.connect()
    con.register("orders", orders)
    con.register("users", users)
    con.register("__target__", target)

    from hopkeeper.expr import DirEdge

    edge = DirEdge("orders", "users", "uid", "uid")
    pagg = PeriodAgg(
        period="week",
        inner_op="mean",
        outer_op="mean",
        edge=edge,
        base=Col("orders", "qty", "numeric"),
        time_col="ts",
    )
    direct = DirEdge("__target__", "users", "uid", "uid")
    sql = build_period_sql(
        period_agg=pagg,
        direct_edges=[direct],
        target_table="__target__",
        target_index_col="__target_index__",
        cutoff_col="date",
        parent_pk="uid",
    )
    out = con.execute(sql).df()
    # Prior weeks: Jan1 week mean=10, Jan8 week mean=20; Jan14 is current week → drop.
    # Future Jan20 excluded by bucket < trunc(cutoff).
    assert abs(float(out["feat"].iloc[0]) - 15.0) < 1e-6


def test_period_no_leak_future_only():
    import duckdb

    orders = pd.DataFrame(
        {
            "oid": [1],
            "uid": [1],
            "qty": [5.0],
            "ts": pd.to_datetime(["2020-02-01"]),
        }
    )
    users = pd.DataFrame({"uid": [1], "age": [30.0]})
    target = pd.DataFrame(
        {
            "__target_index__": [0],
            "uid": [1],
            "date": pd.to_datetime(["2020-01-15"]),
        }
    )
    con = duckdb.connect()
    con.register("orders", orders)
    con.register("users", users)
    con.register("__target__", target)
    from hopkeeper.expr import DirEdge

    edge = DirEdge("orders", "users", "uid", "uid")
    pagg = PeriodAgg(
        period="week",
        inner_op="mean",
        outer_op="mean",
        edge=edge,
        base=Col("orders", "qty", "numeric"),
        time_col="ts",
    )
    sql = build_period_sql(
        period_agg=pagg,
        direct_edges=[DirEdge("__target__", "users", "uid", "uid")],
        target_table="__target__",
        target_index_col="__target_index__",
        cutoff_col="date",
        parent_pk="uid",
    )
    out = con.execute(sql).df()
    assert pd.isna(out["feat"].iloc[0])
