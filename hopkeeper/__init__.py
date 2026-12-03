"""HopKeeper: hop-synchronous Direct and Agg features for relational tables."""

from .count import CountSummary, count_agg_hop, count_relbench, plan_agg_hop
from .directed_plan import plan_directed, plan_names, summarize_plan
from .execute import compute_agg_hop_matrix
from .expr import Agg, Col, Direct, DirEdge, FeatExpr, PlannedFeature, feature_name
from .planner import (
    DEFAULT_AGGS,
    STANDARD_AGGS,
    AggHopPlanner,
    FeatureSpec,
    plan_agg_hop_features,
)
from .relbench import compute_collector_features, compute_features
from .schema import SchemaBundle, schema_bundle_from_frames, schema_bundle_from_relbench
from .session import AggHopSession

__all__ = [
    "Agg",
    "AggHopPlanner",
    "AggHopSession",
    "Col",
    "CountSummary",
    "DEFAULT_AGGS",
    "STANDARD_AGGS",
    "DirEdge",
    "Direct",
    "FeatExpr",
    "FeatureSpec",
    "PlannedFeature",
    "SchemaBundle",
    "compute_agg_hop_matrix",
    "compute_collector_features",
    "compute_features",
    "count_agg_hop",
    "count_relbench",
    "feature_name",
    "plan_agg_hop",
    "plan_agg_hop_features",
    "plan_directed",
    "plan_names",
    "schema_bundle_from_frames",
    "schema_bundle_from_relbench",
    "summarize_plan",
]
