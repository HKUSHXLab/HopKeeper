"""Counting matches the enumerated plan, including higher hop budgets."""

from __future__ import annotations

from hopkeeper.count import count_agg_hop, plan_agg_hop, walk_end_counts
from hopkeeper.schema import SchemaBundle, TableSchema, graph_from_schema_bundle


def _bundle() -> SchemaBundle:
    # tiny chain: target-a-b-c
    tables = {
        "__target__": TableSchema("__target__", {"date": "datetime"}),
        "a": TableSchema(
            "a",
            {"x": "numeric", "g": "categorical"},
            pkey="aid",
            fkeys={},
        ),
        "b": TableSchema(
            "b",
            {"y": "numeric"},
            pkey="bid",
            fkeys={"aid": "a"},
        ),
        "c": TableSchema(
            "c",
            {"z": "categorical"},
            pkey="cid",
            fkeys={"bid": "b"},
        ),
    }
    return SchemaBundle(tables=tables, entity_table="a", entity_pk="aid")


def test_multipath_count_matches_plan_length():
    b = _bundle()
    for H in range(0, 5):
        summary = count_agg_hop(b, H, mode="multipath")
        specs = plan_agg_hop(b, H, mode="multipath")
        assert summary.total == len(specs), (H, summary.total, len(specs))


def test_dp_walk_counts_positive():
    b = _bundle()
    g = graph_from_schema_bundle(b)
    ends = walk_end_counts(g, "__target__", 3)
    assert ends[(1, "a")] >= 1
    assert ends[(2, "b")] >= 1


def test_modes_differ_when_cycles():
    # with back-edges via undirected graph, multipath >= unique
    b = _bundle()
    m = count_agg_hop(b, 3, mode="multipath").total
    u = count_agg_hop(b, 3, mode="unique_hop_table").total
    bfs = count_agg_hop(b, 3, mode="bfs_table").total
    assert m >= u >= bfs
