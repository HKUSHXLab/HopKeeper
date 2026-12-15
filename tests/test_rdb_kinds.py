"""A FastDFS RDB type chooses the planned kind, ahead of the pandas dtype."""

from __future__ import annotations

import pandas as pd

from hopkeeper.directed_plan import plan_directed
from hopkeeper.execute import bundle_from_rdb


class _Column:
    def __init__(self, name: str, dtype: str):
        self.name = name
        self.dtype = dtype


class _Table:
    def __init__(self, columns: list[_Column], primary_key: str):
        self.columns = columns
        self.primary_key = primary_key
        self.time_column = None


class _RDB:
    def __init__(self, tables, metas, relationships):
        self.table_names = list(tables)
        self._tables = tables
        self._metas = metas
        self._relationships = relationships

    def get_table(self, name):
        return self._tables[name]

    def get_table_metadata(self, name):
        return self._metas[name]

    def get_relationships(self):
        return self._relationships


def test_rdb_float_bool_is_numeric_and_text_is_not_aggregated():
    users = pd.DataFrame({"uid": ["u1"], "age": [20]})
    orders = pd.DataFrame(
        {
            "oid": ["o1", "o2"],
            "uid": ["u1", "u1"],
            "flag": [True, False],
            "channel": ["web", "app"],
            "note": ["alpha story", "beta story"],
        }
    )
    rdb = _RDB(
        {"users": users, "orders": orders},
        {
            "users": _Table(
                [_Column("uid", "primary_key"), _Column("age", "float")],
                "uid",
            ),
            "orders": _Table(
                [
                    _Column("oid", "primary_key"),
                    _Column("uid", "foreign_key"),
                    _Column("flag", "float"),
                    _Column("channel", "category"),
                    _Column("note", "text"),
                ],
                "oid",
            ),
        },
        [("orders", "uid", "users", "uid")],
    )
    bundle = bundle_from_rdb(
        rdb,
        entity_table="users",
        target_frame=pd.DataFrame({"uid": ["u1"]}),
        key_mappings={"uid": "users.uid"},
    )
    kinds = bundle.tables["orders"].columns
    assert kinds["flag"] == "numeric"
    assert kinds["channel"] == "categorical"
    assert kinds["note"] == "text"
    assert kinds["uid"] == "id"

    names = {
        p.name
        for p in plan_directed(
            bundle,
            agg_hop=2,
            max_nest=1,
            aggregators=("max", "mode", "num_unique", "all", "any"),
        )
    }
    assert "users[uid].MAX(orders[uid].flag)" in names
    assert "users[uid].MODE(orders[uid].channel)" in names
    assert "users[uid].ALL(orders[uid].flag)" not in names
    assert not any("note" in name for name in names)
