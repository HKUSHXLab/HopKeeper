"""Warm session: plan agg_hop once, reuse DuckDB SQL across target splits."""

from __future__ import annotations

import logging
import weakref
from typing import Any, Dict, List, Optional

import pandas as pd

from .directed_plan import DEFAULT_PERIODS
from .execute import plan_features_for_rdb
from .expr import PlannedFeature
from .periodic import compute_period_features_for_planned, unwrap_period_root
from .planner import DEFAULT_AGGS

logger = logging.getLogger(__name__)


class AggHopSession:
    """Plan once with ``plan_directed`` and reuse the compiled SQL across splits."""

    def __init__(
        self,
        rdb,
        key_mappings: Dict[str, str],
        *,
        entity_table: str,
        agg_hop: int,
        max_nest: int = 2,
        aggregators: tuple[str, ...] = DEFAULT_AGGS,
        cutoff_time_column: Optional[str] = None,
        config: Any = None,
        periodic: bool = False,
        periods: tuple[str, ...] = DEFAULT_PERIODS,
        period_outer_aggs: tuple[str, ...] | None = None,
    ):
        from fastdfs.dfs.base_engine import DFSConfig, get_dfs_engine
        from fastdfs.dfs.dfs2sql_engine import DFS2SQLEngine

        if config is None:
            config = DFSConfig(
                engine="dfs2sql",
                use_cutoff_time=bool(cutoff_time_column),
                max_depth=agg_hop,
            )
        self._rdb = rdb.canonicalize_key_types()
        self._rdb.validate_key_consistency()
        self._key_mappings = dict(key_mappings)
        self._entity_table = entity_table
        self._agg_hop = int(agg_hop)
        self._max_nest = int(max_nest)
        self._aggregators = aggregators
        self._cutoff_time_column = cutoff_time_column
        self._periodic = bool(periodic)
        self._periods = tuple(periods)
        self._period_outer_aggs = period_outer_aggs
        self._config = config
        self._engine: DFS2SQLEngine = get_dfs_engine("dfs2sql", config)  # type: ignore[assignment]

        self._builder = None
        self._finalizer = None
        self._features: Optional[List[Any]] = None
        self._planned: Optional[List[PlannedFeature]] = None
        self._period_planned: List[PlannedFeature] = []
        self._bundle = None
        self._hop_by_name: Dict[str, int] = {}
        self._sqls = None
        self._sql_column_order: Optional[List[str]] = None
        self._cutoff_time_col_name: Optional[str] = None
        self._feature_renames: Dict[str, str] = {}
        self._cutoff_dtype = None
        self.feature_columns_: Optional[List[str]] = None
        self.n_features_: int = 0
        self._prepared = False
        self._closed = False
        self._n_plan_calls = 0
        self._n_target_ingest_calls = 0

    def __enter__(self) -> "AggHopSession":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._finalizer is not None:
            self._finalizer()
        self._builder = None

    @property
    def planned(self) -> Optional[List[PlannedFeature]]:
        return self._planned

    @property
    def hop_by_name(self) -> Dict[str, int]:
        """Materialized column base name / FT ``get_name()`` → IR hop."""
        return self._hop_by_name

    def compute(self, target_dataframe: pd.DataFrame) -> pd.DataFrame:
        from fastdfs.dfs.base_engine import coerce_target_key_types
        from fastdfs.dfs.session import DFSSessionError

        if self._closed:
            raise DFSSessionError("AggHopSession is closed.")
        if len(target_dataframe) == 0 and not self._prepared:
            raise DFSSessionError(
                "First AggHopSession.compute() needs at least one row to plan features."
            )

        frame = target_dataframe.copy(deep=False)
        coerce_target_key_types(self._rdb, frame, self._key_mappings)
        target_df_with_index, target_df_for_engine = self._engine._prepare_target_for_engine(
            frame, self._key_mappings, self._cutoff_time_column
        )

        cutoff_col = self._cutoff_time_column
        if self._prepared and cutoff_col is not None:
            if len(target_df_for_engine) == 0:
                target_df_for_engine[cutoff_col] = target_df_for_engine[cutoff_col].astype(
                    self._cutoff_dtype
                )
            else:
                is_numeric = pd.api.types.is_numeric_dtype
                this_kind = (
                    "numeric"
                    if is_numeric(target_df_for_engine[cutoff_col].dtype)
                    else "datetime"
                )
                first_kind = (
                    "numeric" if is_numeric(self._cutoff_dtype) else "datetime"
                )
                if this_kind != first_kind:
                    raise DFSSessionError(
                        f"Cutoff column kind mismatch: {this_kind} vs {first_kind}"
                    )

        just_planned = not self._prepared
        if just_planned:
            self._plan_and_ingest(target_df_for_engine)
            if cutoff_col is not None:
                self._cutoff_dtype = target_df_for_engine[cutoff_col].dtype
        if not self._features and not self._period_planned:
            return target_df_with_index.drop(columns="__target_index__")
        if not just_planned:
            self._ingest_target(target_df_for_engine)

        if self._features:
            feature_matrix = self._engine.execute_and_assemble(
                self._sqls,
                db=self._builder.db,
                target_dataframe=target_df_for_engine,
                column_order=self._sql_column_order,
                config=self._config,
                cutoff_time_col_name=self._cutoff_time_col_name,
            )
            if self._feature_renames:
                feature_matrix = feature_matrix.rename(
                    columns=self._feature_renames, copy=False
                )
        else:
            feature_matrix = target_df_for_engine[["__target_index__"]].copy()

        feature_matrix = self._attach_period_features(feature_matrix)

        if self.feature_columns_ is None:
            self.feature_columns_ = [
                c for c in feature_matrix.columns if c != "__target_index__"
            ]
            self.n_features_ = len(self.feature_columns_)
        else:
            feature_matrix = feature_matrix[
                ["__target_index__"] + self.feature_columns_
            ]
        return self._engine._join_features_to_target(
            target_df_with_index, feature_matrix, target_dataframe.index
        )

    def _attach_period_features(self, feature_matrix: pd.DataFrame) -> pd.DataFrame:
        if not self._period_planned or self._cutoff_time_column is None:
            return feature_matrix
        assert self._builder is not None and self._bundle is not None
        parent_pk = {
            n: (t.pkey or self._bundle.entity_pk or "primary_key")
            for n, t in self._bundle.tables.items()
        }
        period_df = compute_period_features_for_planned(
            self._builder.db,
            self._period_planned,
            target_table="__target__",
            target_index_col="__target_index__",
            cutoff_col=self._cutoff_time_column,
            parent_pk_lookup=parent_pk,
        )
        # Rename IR names → d{hop}__name to match fastdfs convention.
        renames = {}
        for p in self._period_planned:
            src = p.name
            dst = f"d{p.hops}__{p.name}"
            if src in period_df.columns:
                renames[src] = dst
                self._hop_by_name[dst] = p.hops
                self._hop_by_name.setdefault(src, p.hops)
        period_df = period_df.rename(columns=renames)
        keep = ["__target_index__"] + [
            c for c in period_df.columns if c != "__target_index__"
        ]
        period_df = period_df[keep]
        out = feature_matrix.merge(period_df, on="__target_index__", how="left")
        return out

    def _ingest_target(self, target_df_for_engine: pd.DataFrame) -> None:
        self._engine.ingest_or_replace_target(
            self._builder,
            target_df_for_engine,
            "__target_index__",
            self._cutoff_time_column,
            list(self._key_mappings),
            replace=True,
        )
        self._n_target_ingest_calls += 1

    def _plan_and_ingest(self, target_df_for_engine: pd.DataFrame) -> None:
        from fastdfs.dfs.base_engine import dfs_feature_renames
        from fastdfs.dfs.dfs2sql_engine import release_duckdb

        bundle, planned, features, hop_by_name = plan_features_for_rdb(
            self._rdb,
            target_df_for_engine,
            self._key_mappings,
            entity_table=self._entity_table,
            agg_hop=self._agg_hop,
            max_nest=self._max_nest,
            aggregators=self._aggregators,
            periodic=self._periodic,
            periods=self._periods,
            period_outer_aggs=self._period_outer_aggs,
        )
        self._n_plan_calls += 1
        self._bundle = bundle
        self._planned = planned
        self._period_planned = [
            p for p in planned if unwrap_period_root(p.expr) is not None
        ]
        self._features = features
        self._hop_by_name = dict(hop_by_name)
        if not features and not self._period_planned:
            self.feature_columns_ = []
            self.n_features_ = 0
            self._prepared = True
            return

        self._feature_renames = dfs_feature_renames(features) if features else {}
        for old, new in self._feature_renames.items():
            if old in self._hop_by_name:
                self._hop_by_name[new] = self._hop_by_name[old]
        builder, engine_path = self._engine.open_builder(self._config)
        temp_db_path = engine_path if self._config.engine_path is None else None
        finalizer = weakref.finalize(self, release_duckdb, builder.db, temp_db_path)
        try:
            # ingest_rdb_tables needs a feature list for schema; empty list OK if
            # we still ingest tables for period SQL.
            self._engine.ingest_rdb_tables(builder, self._rdb, features or [])
            self._builder = builder
            self._finalizer = finalizer
            self._ingest_target(target_df_for_engine)
            if features:
                sqls, column_order, cutoff_time_col_name = self._engine.plan_feature_sqls(
                    builder,
                    features,
                    self._cutoff_time_column,
                    self._config,
                )
            else:
                sqls, column_order, cutoff_time_col_name = [], None, self._cutoff_time_column
        except BaseException:
            finalizer()
            self._builder = None
            self._finalizer = None
            raise

        self._sqls = sqls
        self._sql_column_order = column_order
        self._cutoff_time_col_name = cutoff_time_col_name
        self._prepared = True
        if self._period_planned:
            logger.info(
                "period aggregates on periods=%s planned=%s",
                list(self._periods),
                len(self._period_planned),
            )
