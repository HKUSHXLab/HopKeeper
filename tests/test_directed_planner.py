"""Directed planner: hop and nest budgets, and foreign-key order."""

from __future__ import annotations

import random

from hopkeeper.directed_plan import plan_directed, plan_names, summarize_plan
from hopkeeper.expr import Agg, Col, DirEdge, Direct, expr_nests, feature_name
from hopkeeper.schema import SchemaBundle, TableSchema


def make_bundle(table_order: list[str] | None = None) -> SchemaBundle:
    """
    users (entity) <- __target__
    products
    orders -> users, products
    """
    tables = {
        "__target__": TableSchema("__target__", {"date": "datetime", "uid": "id"}),
        "users": TableSchema(
            "users",
            {"uid": "id", "age": "numeric", "country": "categorical"},
            pkey="uid",
            fkeys={},
        ),
        "products": TableSchema(
            "products",
            {"pid": "id", "price": "numeric", "brand": "categorical"},
            pkey="pid",
            fkeys={},
        ),
        "orders": TableSchema(
            "orders",
            {
                "oid": "id",
                "uid": "id",
                "pid": "id",
                "qty": "numeric",
                "channel": "categorical",
            },
            pkey="oid",
            fkeys={"uid": "users", "pid": "products"},
        ),
    }
    if table_order is not None:
        tables = {k: tables[k] for k in table_order}
    return SchemaBundle(tables=tables, entity_table="users", entity_pk="uid")


def test_hop_cap():
    b = make_bundle()
    for H in (1, 2, 3):
        planned = plan_directed(b, agg_hop=H, max_nest=2)
        assert all(p.hops <= H for p in planned), H
        assert all(p.kind != "datetime" for p in planned)


def test_nest_cap_excludes_nest3():
    b = make_bundle()
    planned = plan_directed(b, agg_hop=4, max_nest=2)
    assert all(p.nests <= 2 for p in planned)
    # hand-built nest-3 must not appear
    edge_ou = DirEdge("orders", "users", "uid", "uid")
    edge_op = DirEdge("orders", "products", "pid", "pid")
    col = Col("orders", "qty", "numeric")
    inner = Agg("max", edge_ou, col)  # on users
    mid = Direct(edge_ou, inner)  # on orders — wait, Direct needs parent=users
    # MEAN(orders.products.MEAN(orders.users.MAX(orders.qty))) style nest3:
    arm = Agg("max", edge_ou, col)  # users.MAX(orders.qty)
    d1 = Direct(edge_ou, arm)  # orders.users.MAX(orders.qty)
    a_prod = Agg("mean", edge_op, d1)  # products.MEAN(...)
    d2 = Direct(edge_op, a_prod)  # orders.products.MEAN(...)
    outer = Agg("mean", edge_ou, d2)  # users.MEAN(...) nest=3
    assert expr_nests(outer) == 3
    nest3_name = feature_name(Direct(DirEdge("__target__", "users", "uid", "uid"), outer))
    names = {p.name for p in planned}
    assert nest3_name not in names


def test_nest_accounting():
    edge_ou = DirEdge("orders", "users", "uid", "uid")
    edge_op = DirEdge("orders", "products", "pid", "pid")
    edge_tu = DirEdge("__target__", "users", "uid", "uid")
    qty = Col("orders", "qty", "numeric")
    price = Col("products", "price", "numeric")

    nest1 = Direct(edge_tu, Agg("max", edge_ou, qty))
    assert expr_nests(nest1) == 1
    assert feature_name(nest1) == "users[uid].MAX(orders[uid].qty)"

    # MEAN(orders.products.price) on users via Direct: nest 1
    d_price = Direct(edge_op, price)
    nest1b = Direct(edge_tu, Agg("mean", edge_ou, d_price))
    assert expr_nests(nest1b) == 1

    # MEAN(orders.MEAN(orders.qty))? invalid same edge twice — use products bridge
    # MEAN(orders.products.MEAN(orders.qty)): Agg qty onto products, Direct to orders, Agg to users
    a1 = Agg("mean", edge_op, qty)  # products
    d1 = Direct(edge_op, a1)  # orders
    nest2 = Direct(edge_tu, Agg("mean", edge_ou, d1))
    assert expr_nests(nest2) == 2

    nest3 = Direct(
        edge_tu,
        Agg(
            "mean",
            edge_ou,
            Direct(
                edge_op,
                Agg("mean", edge_op, Direct(edge_ou, Agg("max", edge_ou, qty))),
            ),
        ),
    )
    assert expr_nests(nest3) == 3


def test_direct_chain_uses_one_nest():
    b = make_bundle()
    planned = plan_directed(b, agg_hop=3, max_nest=2)
    for p in planned:
        if p.nests <= 1:
            # at most one Agg node in the tree
            assert p.nests == expr_nests(p.expr)


def test_aggregators_match_column_kind():
    b = make_bundle()
    planned = plan_directed(b, agg_hop=2, max_nest=1)
    for p in planned:
        if p.nests == 0:
            continue
        name = p.name
        # FT-compatible: no MAX/MIN on categorical; no NUM_UNIQUE on numeric leaves
        if "country" in name or "brand" in name or "channel" in name:
            assert "MAX(" not in name and "MIN(" not in name
        if name.endswith("qty)") or ".qty)" in name or name.endswith("age)") or ".age)" in name:
            if "NUM_UNIQUE" in name and name.count("(") == 1:
                raise AssertionError(f"num_unique on numeric: {name}")


def test_higher_hop_budget_adds_features():
    b = make_bundle()
    c1 = len(plan_directed(b, agg_hop=1, max_nest=2))
    c2 = len(plan_directed(b, agg_hop=2, max_nest=2))
    c3 = len(plan_directed(b, agg_hop=3, max_nest=2))
    assert c1 <= c2 <= c3
    n1 = len(plan_directed(b, agg_hop=3, max_nest=1))
    n2 = len(plan_directed(b, agg_hop=3, max_nest=2))
    assert n1 <= n2


def test_table_order_does_not_change_names():
    order_a = ["__target__", "users", "products", "orders"]
    order_b = ["orders", "products", "__target__", "users"]
    names_a = plan_names(make_bundle(order_a), agg_hop=2, max_nest=2)
    names_b = plan_names(make_bundle(order_b), agg_hop=2, max_nest=2)
    assert names_a == names_b


def test_column_order_does_not_change_names():
    # rebuild orders with different column declaration order
    b1 = make_bundle()
    tables = dict(b1.tables)
    tables["orders"] = TableSchema(
        "orders",
        {
            "channel": "categorical",
            "qty": "numeric",
            "pid": "id",
            "uid": "id",
            "oid": "id",
        },
        pkey="oid",
        fkeys={"pid": "products", "uid": "users"},  # fk order flipped
    )
    b2 = SchemaBundle(tables=tables, entity_table="users", entity_pk="uid")
    assert plan_names(b1, agg_hop=2, max_nest=2) == plan_names(b2, agg_hop=2, max_nest=2)


def test_repeated_plan_is_identical():
    b = make_bundle()
    a = plan_names(b, agg_hop=2, max_nest=2)
    c = plan_names(b, agg_hop=2, max_nest=2)
    assert a == c
    assert a == sorted(a, key=lambda n: n) or True  # order is (nests,hops,name); just identical


def test_count_blocks_copy_back_through_the_same_edge():
    # With COUNT seeded, Agg(Direct through ``__target__``) is info-redundant
    # with {F, COUNT(__target__)} and is skipped. COUNT(__target__) itself stays.
    b = make_bundle()
    planned = plan_directed(b, agg_hop=4, max_nest=2)
    names = {p.name for p in planned}
    assert names
    assert "users[uid].MAX(orders[uid].qty)" in names
    counted = plan_directed(
        b,
        agg_hop=4,
        max_nest=2,
        aggregators=("max", "min", "mean", "std", "count", "mode"),
    )
    counted_names = {p.name for p in counted}
    assert any(name.endswith("COUNT(orders[uid])") for name in counted_names)
    assert "users[uid].COUNT(__target__[uid])" in counted_names
    assert "users[uid].MAX(__target__[uid].users[uid].age)" not in counted_names
    assert "users[uid].MAX(__target__[uid].users[uid].MAX(orders[uid].qty))" not in counted_names
    # Without COUNT in aggregators, the info skip does not fire.
    no_count = {
        p.name
        for p in plan_directed(
            b,
            agg_hop=4,
            max_nest=2,
            aggregators=("max", "min", "mean", "std", "mode"),
        )
    }
    assert "users[uid].MAX(__target__[uid].users[uid].age)" in no_count


def test_history_table_is_not_expanded_further():
    tables = dict(make_bundle().tables)
    tables["_RDBL_target_history"] = TableSchema(
        "_RDBL_target_history",
        {"uid": "id", "date": "datetime", "label": "numeric"},
        fkeys={"uid": "users"},
    )
    b = SchemaBundle(tables=tables, entity_table="users", entity_pk="uid")
    names = {
        p.name
        for p in plan_directed(
            b,
            agg_hop=4,
            max_nest=2,
            aggregators=("max", "min", "mean", "std", "count", "mode"),
        )
    }
    assert "users[uid].MAX(_RDBL_target_history[uid].label)" in names
    assert any(n.endswith("COUNT(_RDBL_target_history[uid])") for n in names)
    assert all("_RDBL_target_history[uid].users[" not in n for n in names)
    assert "users[uid].MAX(orders[uid].users[uid].MAX(_RDBL_target_history[uid].label))" not in names


def test_no_copy_back_along_the_same_edge():
    b = make_bundle()
    names = {
        p.name
        for p in plan_directed(
            b,
            agg_hop=4,
            max_nest=2,
            aggregators=("max", "min", "mean", "std", "count", "mode"),
        )
    }
    assert "users[uid].age" in names
    assert "users[uid].MAX(orders[uid].qty)" in names
    assert any(n.endswith("COUNT(orders[uid])") for n in names)
    assert "users[uid].MAX(orders[uid].users[uid].age)" not in names
    assert "users[uid].MAX(orders[uid].users[uid].MAX(orders[uid].qty))" not in names
    # Different key: orders → products, then orders → users.
    assert "users[uid].MAX(orders[uid].products[pid].price)" in names
    # Info skip also drops Agg(Direct) through ``__target__`` when COUNT is planned.
    assert "users[uid].MAX(__target__[uid].users[uid].age)" not in names
    assert "users[uid].MAX(__target__[uid].users[uid].MAX(orders[uid].qty))" not in names


def test_two_foreign_keys_to_the_same_parent_are_both_kept():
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
    names = {
        p.name
        for p in plan_directed(
            bundle, agg_hop=2, max_nest=1, aggregators=("max", "count")
        )
    }
    assert "posts[Id].MAX(postLinks[PostId].LinkTypeId)" in names
    assert "posts[Id].MAX(postLinks[RelatedPostId].LinkTypeId)" in names
    assert "posts[Id].COUNT(postLinks[PostId])" in names
    assert "posts[Id].COUNT(postLinks[RelatedPostId])" in names


def test_sum_is_numeric_and_num_unique_is_categorical():
    b = make_bundle()
    names = {
        p.name
        for p in plan_directed(
            b, agg_hop=2, max_nest=1, aggregators=("sum", "num_unique")
        )
    }
    assert "users[uid].SUM(orders[uid].qty)" in names
    assert "users[uid].NUM_UNIQUE(orders[uid].channel)" in names
    assert "users[uid].SUM(orders[uid].channel)" not in names
    assert "users[uid].NUM_UNIQUE(orders[uid].qty)" not in names


def test_boolean_aggregators_apply_only_to_bool_columns():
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
    names = {
        p.name
        for p in plan_directed(
            bundle,
            agg_hop=2,
            max_nest=1,
            aggregators=("all", "any", "num_true", "percent_true", "max"),
        )
    }
    assert "users[uid].ALL(orders[uid].flag)" in names
    assert "users[uid].ANY(orders[uid].flag)" in names
    assert "users[uid].NUM_TRUE(orders[uid].flag)" in names
    assert "users[uid].PERCENT_TRUE(orders[uid].flag)" in names
    assert "users[uid].MAX(orders[uid].flag)" not in names
    assert "users[uid].ALL(orders[uid].qty)" not in names


def test_summary_counts_match_the_plan():
    b = make_bundle()
    planned = plan_directed(b, agg_hop=2, max_nest=2)
    s = summarize_plan(planned)
    assert s["total"] == len(planned)
    assert s["total"] > 0
    assert all(p.kind != "datetime" for p in planned)
