"""Feature expression IR for directed agg_hop planning.

FeatExpr
--------
- ``Col``: base column on a table (0 hops, 0 nests)
- ``Direct``: parent → child copy along one FK edge (+1 hop, nests unchanged)
- ``Agg``: child → parent aggregation along one FK edge (+1 hop, +1 nest)

``hops`` counts PK–FK edges; ``nests`` counts aggregation operators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Union

from .planner import ColKind

AggOp = Literal[
    "max",
    "min",
    "mean",
    "sum",
    "std",
    "count",
    "mode",
    "num_unique",
    "all",
    "any",
    "num_true",
    "percent_true",
]
PeriodName = Literal["day", "week", "month", "quarter", "year"]


@dataclass(frozen=True, order=True)
class DirEdge:
    """Directed FK edge: child (FK table) → parent (PK table)."""

    child: str
    parent: str
    fk_col: str
    pk_col: str

    def key(self) -> tuple[str, str, str, str]:
        return (self.child, self.parent, self.fk_col, self.pk_col)


@dataclass(frozen=True, order=True)
class Col:
    table: str
    column: str
    kind: ColKind


@dataclass(frozen=True, order=True)
class Direct:
    """Place ``base`` (defined on parent) onto the child table via ``edge``."""

    edge: DirEdge
    base: "FeatExpr"


@dataclass(frozen=True, order=True)
class Agg:
    """Aggregate ``base`` (defined on child) onto the parent table via ``edge``."""

    op: AggOp
    edge: DirEdge
    base: "FeatExpr"


@dataclass(frozen=True, order=True)
class PeriodAgg:
    """Hierarchical period aggregation along one FK edge (+1 hop, +1 nest).

    Inner ``inner_op`` aggregates within each ``period`` bucket of ``time_col``
    on the child; outer ``outer_op`` aggregates those bucket values under
    cutoff (current bucket dropped). Same hop/nest cost as ``Agg`` so it is a
    drop-in variant at the same aggregation site.
    """

    period: PeriodName
    inner_op: AggOp
    outer_op: AggOp
    edge: DirEdge
    base: "FeatExpr"
    time_col: str


FeatExpr = Union[Col, Direct, Agg, PeriodAgg]


def expr_hops(expr: FeatExpr) -> int:
    if isinstance(expr, Col):
        return 0
    return 1 + expr_hops(expr.base)


def expr_nests(expr: FeatExpr) -> int:
    if isinstance(expr, Col):
        return 0
    if isinstance(expr, Direct):
        return expr_nests(expr.base)
    return 1 + expr_nests(expr.base)


def expr_kind(expr: FeatExpr) -> ColKind:
    if isinstance(expr, Col):
        return expr.kind
    if isinstance(expr, Direct):
        return expr_kind(expr.base)
    if isinstance(expr, PeriodAgg):
        # Outer aggregate of numeric bucket stats → numeric (incl. mode→skip).
        if expr.outer_op == "mode":
            return "categorical"
        return "numeric"
    # Aggregator output kinds for further nesting
    if expr.op == "mode":
        return "categorical"
    if expr.op in ("all", "any"):
        return "bool"
    return "numeric"


def expr_table(expr: FeatExpr) -> str:
    """Table on which this expression is defined."""
    if isinstance(expr, Col):
        return expr.table
    if isinstance(expr, Direct):
        return expr.edge.child
    return expr.edge.parent


def _ft_op_token(op: str) -> str:
    """Uppercase the aggregator name, matching ``primitive.name.upper()``."""
    return op.upper()


def table_fk_name(table: str, fk_col: str) -> str:
    """Qualify a table by the foreign key used to reach it: ``orders[uid]``.

    The foreign-key column is always included. A bare table name is not a
    unique join when the child has two foreign keys to the same parent.
    """
    return f"{table}[{fk_col}]"


def feature_name(expr: FeatExpr) -> str:
    """Feature name with no ``d{depth}__`` prefix.

    Must match ``FeatureBase.get_name()`` after lowering so hop tagging can
    look up IR hops by materialized column name. Every relationship step is
    ``table[fk_col]``. ``Count`` omits the index column: ``COUNT(child[fk])``.

    PeriodAgg: ``{OUTER}_{PERIOD}_{INNER}(child[fk].base)`` (COUNT omits the
    index column).
    """
    if isinstance(expr, Col):
        return expr.column
    if isinstance(expr, Direct):
        parent = table_fk_name(expr.edge.parent, expr.edge.fk_col)
        return f"{parent}.{feature_name(expr.base)}"
    if isinstance(expr, PeriodAgg):
        token = (
            f"{_ft_op_token(expr.outer_op)}_{expr.period.upper()}_"
            f"{_ft_op_token(expr.inner_op)}"
        )
        child = table_fk_name(expr.edge.child, expr.edge.fk_col)
        if expr.inner_op == "count" and isinstance(expr.base, Col):
            return f"{token}({child})"
        return f"{token}({child}.{feature_name(expr.base)})"
    child = table_fk_name(expr.edge.child, expr.edge.fk_col)
    # Count on an identity/index column → COUNT(child[fk]), not COUNT(child[fk].col).
    if expr.op == "count" and isinstance(expr.base, Col):
        return f"{_ft_op_token(expr.op)}({child})"
    # AggregationFeature naming: PRIM(child[fk].base_name)
    return f"{_ft_op_token(expr.op)}({child}.{feature_name(expr.base)})"


@dataclass(frozen=True, order=True)
class PlannedFeature:
    """One feature rooted at the prediction / target table."""

    expr: FeatExpr
    name: str
    hops: int
    nests: int
    kind: ColKind

    @staticmethod
    def from_expr(expr: FeatExpr) -> "PlannedFeature":
        return PlannedFeature(
            expr=expr,
            name=feature_name(expr),
            hops=expr_hops(expr),
            nests=expr_nests(expr),
            kind=expr_kind(expr),
        )
