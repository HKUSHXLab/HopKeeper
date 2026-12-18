"""Lowering a plan produces one named feature object per expression."""

from __future__ import annotations

import pandas as pd

from hopkeeper.ft_types import AggregationFeature, DirectFeature, IdentityFeature

from hopkeeper.directed_plan import plan_directed
from hopkeeper.expr import Agg, Col, Direct
from hopkeeper.lower import entityset_from_frames, lower_planned
from hopkeeper.schema import SchemaBundle, TableSchema
from tests.test_directed_planner import make_bundle


def _frames():
    return {
        "users": pd.DataFrame(
            {"uid": ["u1", "u2"], "age": [20.0, 30.0], "country": ["US", "UK"]}
        ),
        "products": pd.DataFrame(
            {"pid": ["p1", "p2"], "price": [1.5, 2.5], "brand": ["A", "B"]}
        ),
        "orders": pd.DataFrame(
            {
                "oid": ["o1", "o2", "o3"],
                "uid": ["u1", "u1", "u2"],
                "pid": ["p1", "p2", "p1"],
                "qty": [1.0, 2.0, 3.0],
                "channel": ["web", "app", "web"],
            }
        ),
    }


def test_every_planned_feature_lowers():
    b = make_bundle()
    planned = plan_directed(b, agg_hop=2, max_nest=2)
    es = entityset_from_frames(b, _frames())
    pairs = lower_planned(es, planned)
    assert len(pairs) == len(planned)


def test_label_frame_is_not_aggregated_and_its_count_still_lowers():
    """The planner does not aggregate ``__target__``.

    A hand-built count still lowers. The label frame has no primary key, and
    the EntitySet indexes it on ``__index__``, the same column the count uses.
    """
    from hopkeeper.expr import DirEdge, PlannedFeature

    bundle = make_bundle()
    planned = plan_directed(
        bundle, agg_hop=2, max_nest=2, aggregators=("count",)
    )
    assert all("__target__" not in p.name for p in planned)

    edge = DirEdge("__target__", "users", "uid", "uid")
    expr = Direct(
        edge=edge,
        base=Agg(op="count", edge=edge, base=Col("__target__", "__index__", "id")),
    )
    feature = PlannedFeature.from_expr(expr)
    assert feature.name == "users[uid].COUNT(__target__[uid])"
    assert isinstance(feature.expr.base.base, Col)
    assert feature.expr.base.base.column == "__index__"

    es = entityset_from_frames(bundle, _frames())
    pairs = lower_planned(es, [feature])
    assert len(pairs) == 1
    assert pairs[0][1].get_name() == feature.name


def test_lowered_features_have_names_and_depth():
    b = make_bundle()
    planned = plan_directed(b, agg_hop=2, max_nest=2)
    es = entityset_from_frames(b, _frames())
    pairs = lower_planned(es, planned)
    for _p, f in pairs:
        assert isinstance(f, (IdentityFeature, DirectFeature, AggregationFeature))
        assert f.get_name()
        assert isinstance(f.get_depth(), int)


def test_lowered_names_match_the_plan():
    b = make_bundle()
    # Count names the child through its foreign key and omits the index column.
    planned = plan_directed(
        b, agg_hop=2, max_nest=2, aggregators=("max", "min", "count", "mode")
    )
    es = entityset_from_frames(b, _frames())
    pairs = lower_planned(es, planned)
    mismatches = []
    for p, f in pairs:
        if p.name != f.get_name():
            mismatches.append((p.name, f.get_name()))
    assert mismatches == [], mismatches[:10]
    assert any("COUNT(" in p.name for p, _ in pairs)
    assert any(p.name.endswith("COUNT(orders[uid])") for p, _ in pairs)


def _aggregation(feature):
    if isinstance(feature, AggregationFeature):
        return feature
    for base in feature.base_features:
        found = _aggregation(base)
        if found is not None:
            return found
    return None


def test_sum_and_num_unique_lower_to_those_primitive_names():
    b = make_bundle()
    planned = plan_directed(
        b, agg_hop=2, max_nest=1, aggregators=("sum", "num_unique")
    )
    es = entityset_from_frames(b, _frames())
    pairs = lower_planned(es, planned)
    by_name = {f.get_name(): f for _, f in pairs}
    summed = _aggregation(by_name["users[uid].SUM(orders[uid].qty)"])
    counted = _aggregation(by_name["users[uid].NUM_UNIQUE(orders[uid].channel)"])
    assert summed.primitive.name == "sum"
    assert counted.primitive.name == "num_unique"


def test_boolean_aggregators_lower_to_those_primitive_names():
    tables = {
        "__target__": TableSchema("__target__", {"date": "datetime"}),
        "users": TableSchema(
            "users",
            {"uid": "id", "age": "numeric"},
            pkey="uid",
        ),
        "orders": TableSchema(
            "orders",
            {"oid": "id", "uid": "id", "qty": "numeric", "flag": "bool"},
            pkey="oid",
            fkeys={"uid": "users"},
        ),
    }
    bundle = SchemaBundle(tables=tables, entity_table="users", entity_pk="uid")
    planned = plan_directed(
        bundle,
        agg_hop=2,
        max_nest=1,
        aggregators=("all", "any", "num_true", "percent_true"),
    )
    frames = {
        "users": pd.DataFrame({"uid": ["u1"], "age": [20.0]}),
        "orders": pd.DataFrame(
            {"oid": ["o1", "o2"], "uid": ["u1", "u1"], "qty": [1.0, 2.0], "flag": [True, False]}
        ),
    }
    pairs = lower_planned(entityset_from_frames(bundle, frames), planned)
    by_name = {f.get_name(): f for _, f in pairs}
    expected = {
        "users[uid].ALL(orders[uid].flag)": "all",
        "users[uid].ANY(orders[uid].flag)": "any",
        "users[uid].NUM_TRUE(orders[uid].flag)": "num_true",
        "users[uid].PERCENT_TRUE(orders[uid].flag)": "percent_true",
    }
    for name, primitive in expected.items():
        assert _aggregation(by_name[name]).primitive.name == primitive


def test_self_foreign_key_is_not_planned():
    tables = {
        "__target__": TableSchema("__target__", {"date": "datetime"}),
        "users": TableSchema(
            "users",
            {"uid": "id", "age": "numeric", "parent_uid": "id"},
            pkey="uid",
            fkeys={"parent_uid": "users"},  # self-FK
        ),
    }
    b = SchemaBundle(tables=tables, entity_table="users", entity_pk="uid")
    # should not recurse forever
    planned = plan_directed(b, agg_hop=3, max_nest=2)
    assert len(planned) >= 1
    assert all(p.hops <= 3 for p in planned)


def test_two_foreign_keys_lower_to_distinct_names():
    tables = {
        "__target__": TableSchema("__target__", {"date": "datetime"}),
        "posts": TableSchema(
            "posts",
            {"Id": "id", "Score": "numeric"},
            pkey="Id",
        ),
        "postLinks": TableSchema(
            "postLinks",
            {
                "Id": "id",
                "PostId": "id",
                "RelatedPostId": "id",
                "LinkTypeId": "numeric",
            },
            pkey="Id",
            fkeys={"PostId": "posts", "RelatedPostId": "posts"},
        ),
    }
    bundle = SchemaBundle(tables=tables, entity_table="posts", entity_pk="Id")
    frames = {
        "posts": pd.DataFrame({"Id": ["p1", "p2"], "Score": [1.0, 2.0]}),
        "postLinks": pd.DataFrame(
            {
                "Id": ["l1", "l2"],
                "PostId": ["p1", "p2"],
                "RelatedPostId": ["p2", "p1"],
                "LinkTypeId": [1.0, 3.0],
            }
        ),
    }
    planned = plan_directed(
        bundle, agg_hop=2, max_nest=1, aggregators=("max", "count")
    )
    pairs = lower_planned(entityset_from_frames(bundle, frames), planned)
    lowered = {f.get_name() for _p, f in pairs}
    assert "posts[Id].MAX(postLinks[PostId].LinkTypeId)" in lowered
    assert "posts[Id].MAX(postLinks[RelatedPostId].LinkTypeId)" in lowered
    assert all(p.name == f.get_name() for p, f in pairs)
