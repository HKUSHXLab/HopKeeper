"""Directed, order-invariant agg_hop planner (Featuretools AGG/DIRECT semantics).

- ``Direct``: parent feature → child (+1 hop, nest unchanged)
- ``Agg``: child feature → parent (+1 hop, +1 nest)
- Self-referential FKs are skipped.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .expr import (
    Agg,
    Col,
    DirEdge,
    Direct,
    FeatExpr,
    PeriodAgg,
    PlannedFeature,
    expr_kind,
    feature_name,
    table_fk_name,
)
from .planner import DEFAULT_AGGS, ColKind
from .schema import SchemaBundle

DEFAULT_PERIODS: tuple[str, ...] = ("week", "month", "quarter", "year")
# Period hierarchy is numeric-only for now (same as inner numeric aggs / count).
_PERIOD_OPS = frozenset({"max", "min", "mean", "sum", "std", "count"})


def ft_aggs_for_kind(
    kind: ColKind,
    aggregators: tuple[str, ...],
    *,
    datetime_as_numeric: bool = True,
) -> list[str]:
    """Aggregators Featuretools will accept for ``AggregationFeature`` input types."""
    aggs = set(aggregators)
    order = [a for a in aggregators if a != "count"]
    # FT NumUnique rejects numeric/double; Max/Min reject datetime without numeric cast.
    if kind == "numeric" or (kind == "datetime" and datetime_as_numeric):
        # datetime handled as numeric only after epoch preprocess; still skip raw datetime
        if kind == "datetime":
            return []
        allowed = {"max", "min", "mean", "sum", "std"}
        return [a for a in order if a in allowed and a in aggs]
    if kind == "datetime":
        return []
    if kind == "categorical":
        # FT Mode/NumUnique require Semantic Tags=['category'] (not Boolean).
        allowed = {"mode", "num_unique"}
        return [a for a in order if a in allowed and a in aggs]
    if kind == "bool":
        # Featuretools keeps boolean columns off numeric and category primitives.
        allowed = {"all", "any", "num_true", "percent_true"}
        return [a for a in order if a in allowed and a in aggs]
    # text matches NaturalLanguage, which has no column aggregation.
    return []


def directed_edges_from_bundle(bundle: SchemaBundle) -> list[DirEdge]:
    """Sorted directed FK edges, including synthetic ``__target__ → entity``."""
    edges: list[DirEdge] = []
    entity = bundle.tables[bundle.entity_table]
    pk = bundle.entity_pk or entity.pkey or "primary_key"
    target_fk = bundle.target_entity_fk or pk
    # target is child of entity (label rows FK to entity PK)
    edges.append(
        DirEdge(
            child=bundle.target_table,
            parent=bundle.entity_table,
            fk_col=target_fk,
            pk_col=pk,
        )
    )
    for tname in sorted(bundle.tables.keys()):
        if tname == bundle.target_table:
            continue
        table = bundle.tables[tname]
        for fk_col in sorted((table.fkeys or {}).keys()):
            parent = table.fkeys[fk_col]
            if parent == tname:
                # A table that points at itself is not expanded.
                continue
            if parent not in bundle.tables:
                continue
            pk_col = bundle.tables[parent].pkey or fk_col
            edges.append(
                DirEdge(child=tname, parent=parent, fk_col=fk_col, pk_col=pk_col)
            )
    return sorted(set(edges), key=lambda e: e.key())


def _out_kind(op: str, _in_kind: ColKind) -> ColKind:
    if op == "mode":
        return "categorical"
    return "numeric"


def plan_directed(
    bundle: SchemaBundle,
    *,
    agg_hop: int,
    max_nest: int = 2,
    aggregators: tuple[str, ...] = DEFAULT_AGGS,
    datetime_as_numeric: bool = True,
    include_nest0_non_target: bool = False,
    periodic: bool = False,
    periods: tuple[str, ...] = DEFAULT_PERIODS,
    period_outer_aggs: tuple[str, ...] | None = None,
) -> list[PlannedFeature]:
    """
    Plan features on ``bundle.target_table`` with hops ≤ ``agg_hop`` and
    nests ≤ ``max_nest``.

    By default only nest-0 columns **on the target** are kept as passthrough;
    nest-0 identities on other tables are used as bases but not emitted unless
    pulled via Direct/Agg onto the target (or ``include_nest0_non_target``).

    When ``periodic`` is true, every timed-child ``Agg`` site also emits a
    hierarchical ``PeriodAgg`` per period. ``period_outer_aggs`` defaults to
    matching the inner op (same outer as inner); pass an explicit tuple to use
    a fixed outer-agg set for every inner op.
    """
    if agg_hop < 0:
        raise ValueError(agg_hop)
    if max_nest < 0:
        raise ValueError(max_nest)
    period_list = tuple(p.lower() for p in periods) if periodic else ()
    if periodic:
        from .periodic import validate_periods

        period_list = validate_periods(period_list)

    schema = bundle.column_kinds()
    edges = directed_edges_from_bundle(bundle)
    # parent -> edges where this is parent; child -> edges where this is child
    as_parent: dict[str, list[DirEdge]] = defaultdict(list)
    as_child: dict[str, list[DirEdge]] = defaultdict(list)
    for e in edges:
        as_parent[e.parent].append(e)
        as_child[e.child].append(e)

    # feats[table][(hops, nests)] -> dict[name -> FeatExpr]
    feats: dict[str, dict[tuple[int, int], dict[str, FeatExpr]]] = defaultdict(
        lambda: defaultdict(dict)
    )

    skip_cols = {"__index__"}
    for tname in sorted(schema.keys()):
        for col in sorted(schema[tname].keys()):
            kind = schema[tname][col]
            if kind == "id" or col in skip_cols:
                continue
            expr: FeatExpr = Col(table=tname, column=col, kind=kind)
            feats[tname][(0, 0)][feature_name(expr)] = expr

    # Relationship COUNT (fastdfs/tpr-oss): one COUNT per FK edge from child index.
    # Seeded at (hops=1, nests=1) on the parent; Direct/Agg DP propagates further.
    # FT Count requires Semantic Tags=['index'] — only the EntitySet index column works
    # (pkey or synthetic __index__). Never seed Count on data cols.
    # Aggregating ``__target__`` reads the rows of the split being featurized.
    # Training, validation, and test therefore see different counts for the
    # same entity. The history table carries the fit-set past instead.
    # Direct from an entity onto the target row stays: that is how the row
    # receives its features.
    def aggregates_target(edge: DirEdge) -> bool:
        return edge.child == bundle.target_table

    if "count" in aggregators and max_nest >= 1 and agg_hop >= 1:
        for edge in edges:
            if aggregates_target(edge):
                continue
            table = bundle.tables.get(edge.child)
            if table is not None and table.pkey:
                seed_col, seed_kind = table.pkey, "id"
            elif table is not None:
                # Matches entityset_from_frames synthetic index when pkey is missing.
                seed_col, seed_kind = "__index__", "id"
            else:
                continue
            seed = Col(table=edge.child, column=seed_col, kind=seed_kind)
            new = Agg(op="count", edge=edge, base=seed)
            feats[edge.parent][(1, 1)][feature_name(new)] = new
            if periodic and bundle.time_col(edge.child):
                tcol = bundle.time_col(edge.child)
                assert tcol is not None
                outers = (
                    list(period_outer_aggs)
                    if period_outer_aggs is not None
                    else ["count"]
                )
                for period in period_list:
                    for outer in outers:
                        if outer not in _PERIOD_OPS:
                            continue
                        pagg = PeriodAgg(
                            period=period,  # type: ignore[arg-type]
                            inner_op="count",
                            outer_op=outer,  # type: ignore[arg-type]
                            edge=edge,
                            base=seed,
                            time_col=tcol,
                        )
                        feats[edge.parent][(1, 1)][feature_name(pagg)] = pagg

    for h in range(agg_hop):
        for n in range(max_nest + 1):
            # snapshot current layer so we don't use same-iteration results
            layer = {
                t: dict(feats[t].get((h, n), {})) for t in list(feats.keys())
            }
            # Direct: parent@(h,n) -> child@(h+1,n)
            for parent, expr_map in layer.items():
                for edge in as_parent.get(parent, []):
                    # History is a leaf. Copying a feature onto a history row
                    # and aggregating it back repeats the same entity at the
                    # same cutoff.
                    if edge.child == "_RDBL_target_history":
                        continue
                    for _name, base in expr_map.items():
                        new = Direct(edge=edge, base=base)
                        nh, nn = h + 1, n
                        if nh > agg_hop or nn > max_nest:
                            continue
                        feats[edge.child][(nh, nn)][feature_name(new)] = new
            # Agg: child@(h,n) -> parent@(h+1,n+1)
            if n + 1 > max_nest:
                continue
            for child, expr_map in layer.items():
                for edge in as_child.get(child, []):
                    if aggregates_target(edge):
                        continue
                    for _name, base in expr_map.items():
                        # Info-redundancy: Agg(Direct_e(F)) ≈ gate(F, COUNT(e)>0)
                        # (STD → {0, NaN}). Skip when both F and COUNT(e) are
                        # already planned on the parent — including via
                        # ``__target__`` under outer-cutoff Direct semantics.
                        if isinstance(base, Direct) and base.edge == edge:
                            f_name = feature_name(base.base)
                            count_name = f"COUNT({table_fk_name(edge.child, edge.fk_col)})"
                            parent_has_f = any(
                                f_name in em for em in feats[edge.parent].values()
                            )
                            parent_has_c = any(
                                count_name in em
                                for em in feats[edge.parent].values()
                            )
                            if parent_has_f and parent_has_c:
                                continue
                        kin = expr_kind(base)
                        for op in ft_aggs_for_kind(
                            kin,
                            aggregators,
                            datetime_as_numeric=datetime_as_numeric,
                        ):
                            new = Agg(op=op, edge=edge, base=base)  # type: ignore[arg-type]
                            nh, nn = h + 1, n + 1
                            if nh > agg_hop:
                                continue
                            feats[edge.parent][(nh, nn)][feature_name(new)] = new
                            # Hierarchical period variant at the same Agg site.
                            # Leaf Col bases only (row-level timestamps live on child).
                            if (
                                periodic
                                and op in _PERIOD_OPS
                                and isinstance(base, Col)
                                and bundle.time_col(edge.child)
                            ):
                                tcol = bundle.time_col(edge.child)
                                assert tcol is not None
                                outers = (
                                    list(period_outer_aggs)
                                    if period_outer_aggs is not None
                                    else [op]
                                )
                                for period in period_list:
                                    for outer in outers:
                                        if outer not in _PERIOD_OPS:
                                            continue
                                        pagg = PeriodAgg(
                                            period=period,  # type: ignore[arg-type]
                                            inner_op=op,  # type: ignore[arg-type]
                                            outer_op=outer,  # type: ignore[arg-type]
                                            edge=edge,
                                            base=base,
                                            time_col=tcol,
                                        )
                                        feats[edge.parent][(nh, nn)][
                                            feature_name(pagg)
                                        ] = pagg

    root = bundle.target_table
    out: list[PlannedFeature] = []
    seen: set[str] = set()
    for (h, n), expr_map in sorted(feats[root].items()):
        if h > agg_hop or n > max_nest:
            continue
        for name in sorted(expr_map.keys()):
            expr = expr_map[name]
            if n == 0 and h > 0 and not include_nest0_non_target:
                # Direct copy onto the target. A raw datetime is dropped below.
                pass
            if name in seen:
                continue
            # Same cut Featuretools applies after DFS: a raw datetime is not an
            # output feature. Epochtime columns are numeric and stay. The source
            # datetime column remains in the table (retain_original=True).
            if expr_kind(expr) == "datetime":
                continue
            seen.add(name)
            out.append(PlannedFeature.from_expr(expr))

    # Stable order: (nests, hops, name)
    out.sort(key=lambda p: (p.nests, p.hops, p.name))
    return out


def plan_names(
    bundle: SchemaBundle,
    *,
    agg_hop: int,
    max_nest: int = 2,
    aggregators: tuple[str, ...] = DEFAULT_AGGS,
) -> list[str]:
    return [
        p.name
        for p in plan_directed(
            bundle, agg_hop=agg_hop, max_nest=max_nest, aggregators=aggregators
        )
    ]


def summarize_plan(planned: Iterable[PlannedFeature]) -> dict:
    planned = list(planned)
    by_nest: dict[int, int] = defaultdict(int)
    by_hop: dict[int, int] = defaultdict(int)
    for p in planned:
        by_nest[p.nests] += 1
        by_hop[p.hops] += 1
    return {
        "total": len(planned),
        "by_nest": dict(sorted(by_nest.items())),
        "by_hop": dict(sorted(by_hop.items())),
        "names": [p.name for p in planned],
    }
