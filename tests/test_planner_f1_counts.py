"""Planner counts on a small multi-table schema."""

from __future__ import annotations

from hopkeeper.count import count_agg_hop, plan_agg_hop
from hopkeeper.graph import graph_from_edge_list
from hopkeeper.planner import AggHopPlanner
from hopkeeper.schema import SchemaBundle, TableSchema


def _f1_bundle() -> SchemaBundle:
    def T(name, cols, pkey=None, fkeys=None):
        return TableSchema(name, cols, pkey=pkey, fkeys=fkeys or {})

    tables = {
        "__target__": T("__target__", {"date": "datetime"}),
        "drivers": T(
            "drivers",
            {
                "driverRef": "categorical",
                "code": "categorical",
                "forename": "categorical",
                "surname": "categorical",
                "dob": "datetime",
                "nationality": "categorical",
            },
            pkey="driverId",
        ),
        "standings": T(
            "standings",
            {
                "points": "numeric",
                "position": "numeric",
                "wins": "numeric",
                "date": "datetime",
            },
            pkey="driverStandingsId",
            fkeys={"driverId": "drivers", "raceId": "races"},
        ),
        "qualifying": T(
            "qualifying",
            {"number": "numeric", "position": "numeric", "date": "datetime"},
            pkey="qualifyId",
            fkeys={
                "driverId": "drivers",
                "raceId": "races",
                "constructorId": "constructors",
            },
        ),
        "results": T(
            "results",
            {
                "number": "numeric",
                "grid": "numeric",
                "position": "numeric",
                "positionOrder": "numeric",
                "points": "numeric",
                "laps": "numeric",
                "milliseconds": "numeric",
                "fastestLap": "numeric",
                "rank": "numeric",
                "statusId": "numeric",
                "date": "datetime",
            },
            pkey="resultId",
            fkeys={
                "driverId": "drivers",
                "raceId": "races",
                "constructorId": "constructors",
            },
        ),
        "races": T(
            "races",
            {
                "year": "numeric",
                "round": "numeric",
                "name": "categorical",
                "date": "datetime",
                "time": "categorical",
            },
            pkey="raceId",
            fkeys={"circuitId": "circuits"},
        ),
        "constructors": T(
            "constructors",
            {
                "constructorRef": "categorical",
                "name": "categorical",
                "nationality": "categorical",
            },
            pkey="constructorId",
        ),
        "circuits": T(
            "circuits",
            {
                "circuitRef": "categorical",
                "name": "categorical",
                "location": "categorical",
                "country": "categorical",
                "lat": "numeric",
                "lng": "numeric",
                "alt": "numeric",
            },
            pkey="circuitId",
        ),
        "constructor_results": T(
            "constructor_results",
            {"points": "numeric", "date": "datetime"},
            pkey="constructorResultsId",
            fkeys={"raceId": "races", "constructorId": "constructors"},
        ),
        "constructor_standings": T(
            "constructor_standings",
            {
                "points": "numeric",
                "position": "numeric",
                "wins": "numeric",
                "date": "datetime",
            },
            pkey="constructorStandingsId",
            fkeys={"raceId": "races", "constructorId": "constructors"},
        ),
    }
    return SchemaBundle(tables=tables, entity_table="drivers", entity_pk="driverId")


def test_h1_h2_counts_with_default_aggs():
    b = _f1_bundle()
    assert count_agg_hop(b, 1).total == 14
    assert count_agg_hop(b, 2).total == 71
    assert len(plan_agg_hop(b, 1)) == 14
    assert len(plan_agg_hop(b, 2)) == 71


def test_count_matches_plan_through_h4():
    b = _f1_bundle()
    for H in range(0, 5):
        c = count_agg_hop(b, H, mode="multipath").total
        p = len(plan_agg_hop(b, H, mode="multipath"))
        assert c == p, (H, c, p)


def test_deterministic_order():
    b = _f1_bundle()
    a = [s.name for s in plan_agg_hop(b, 2)]
    bnames = [s.name for s in plan_agg_hop(b, 2)]
    assert a == bnames
