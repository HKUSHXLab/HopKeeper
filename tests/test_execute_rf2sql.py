"""rf2sql execution on a synthetic database."""

from __future__ import annotations

import pandas as pd

from fastdfs.api import create_rdb

from hopkeeper.execute import compute_agg_hop_matrix


def _synth_rdb_and_target():
    users = pd.DataFrame(
        {"uid": ["u1", "u2"], "age": [20.0, 30.0], "country": ["US", "UK"]}
    )
    products = pd.DataFrame(
        {"pid": ["p1", "p2"], "price": [1.5, 2.5], "brand": ["A", "B"]}
    )
    orders = pd.DataFrame(
        {
            "oid": ["o1", "o2", "o3"],
            "uid": ["u1", "u1", "u2"],
            "pid": ["p1", "p2", "p1"],
            "qty": [1.0, 2.0, 3.0],
            "channel": ["web", "app", "web"],
        }
    )
    rdb = create_rdb(
        {"users": users, "products": products, "orders": orders},
        primary_keys={"users": "uid", "products": "pid", "orders": "oid"},
        foreign_keys=[
            ("orders", "uid", "users", "uid"),
            ("orders", "pid", "products", "pid"),
        ],
    )
    target = pd.DataFrame(
        {"uid": ["u1", "u2"], "date": pd.to_datetime(["2020-01-01", "2020-01-02"])}
    )
    return rdb, target


def test_matrix_has_one_row_per_target_and_extra_columns():
    rdb, target = _synth_rdb_and_target()
    mat, planned = compute_agg_hop_matrix(
        rdb,
        target,
        {"uid": "users.uid"},
        entity_table="users",
        agg_hop=2,
        max_nest=2,
    )
    assert len(mat) == len(target)
    feat_cols = [c for c in mat.columns if c not in target.columns]
    assert len(feat_cols) == len(set(feat_cols))
    # Identity passthrough `date` may be dropped as overlapping target col
    assert len(feat_cols) >= 4
    assert len(planned) >= len(feat_cols)


def test_numeric_feature_values_are_finite():
    rdb, target = _synth_rdb_and_target()
    mat, _planned = compute_agg_hop_matrix(
        rdb,
        target,
        {"uid": "users.uid"},
        entity_table="users",
        agg_hop=2,
        max_nest=2,
    )
    col = "users[uid].MAX(orders[uid].qty)"
    assert col in mat.columns
    assert mat[col].notna().all()
    assert float(mat.loc[mat["uid"] == "u1", col].iloc[0]) == 2.0


def _column(matrix: pd.DataFrame, name: str) -> str:
    matches = [c for c in matrix.columns if c == name or c.endswith(f"__{name}")]
    assert matches, list(matrix.columns)
    return matches[0]


def test_sum_and_num_unique_values():
    rdb, target = _synth_rdb_and_target()
    mat, _planned = compute_agg_hop_matrix(
        rdb,
        target,
        {"uid": "users.uid"},
        entity_table="users",
        agg_hop=2,
        max_nest=1,
        aggregators=("sum", "num_unique"),
    )
    total = _column(mat, "users[uid].SUM(orders[uid].qty)")
    kinds = _column(mat, "users[uid].NUM_UNIQUE(orders[uid].channel)")
    assert float(mat.loc[mat["uid"] == "u1", total].iloc[0]) == 3.0
    assert float(mat.loc[mat["uid"] == "u2", total].iloc[0]) == 3.0
    assert float(mat.loc[mat["uid"] == "u1", kinds].iloc[0]) == 2.0
    assert float(mat.loc[mat["uid"] == "u2", kinds].iloc[0]) == 1.0


def test_session_reuses_the_same_columns():
    rdb, target = _synth_rdb_and_target()
    mat1, p1 = compute_agg_hop_matrix(
        rdb,
        target,
        {"uid": "users.uid"},
        entity_table="users",
        agg_hop=2,
        max_nest=2,
    )
    # second "split" — same schema, possibly different rows
    target2 = pd.DataFrame(
        {"uid": ["u2"], "date": pd.to_datetime(["2020-02-01"])}
    )
    mat2, p2 = compute_agg_hop_matrix(
        rdb,
        target2,
        {"uid": "users.uid"},
        entity_table="users",
        agg_hop=2,
        max_nest=2,
    )
    assert [x.name for x in p1] == [x.name for x in p2]
    # feature columns (excluding target-native) match order
    f1 = [c for c in mat1.columns if c not in ("uid", "date")]
    f2 = [c for c in mat2.columns if c not in ("uid", "date")]
    assert f1 == f2
    assert len(mat2) == 1
