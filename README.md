# HopKeeper

HopKeeper builds features for a relational prediction table. A feature lives on one table. Two operators move it along a foreign-key edge, directed from the child table to the parent table:

- **Direct** copies a feature from the parent onto the child. The hop increases by 1. The nest does not.
- **Agg** aggregates a feature from the child onto the parent. The hop increases by 1 and the nest increases by 1.

Each pass reads only features from the previous hop, so a feature created in that pass is not expanded until the next hop. Foreign keys are sorted before planning, so declaration order does not change the feature set. Only features that land on the prediction table are returned.

`agg_hop` is the hop budget. `max_nest` is the cap on stacked aggregators (default 2). Direct steps do not spend nest.

## Install

```bash
pip install -e ".[dev]"
```

Planning does not need anything else. Computing a matrix needs [FastDFS](https://github.com/HKUSHXLab/fastdfs) checked out on the `hopkeeper` branch and installed (`pip install -e /path/to/fastdfs`). That branch reads the feature objects in `hopkeeper/ft_types.py`. Those objects follow the Featuretools 1.31 classes FastDFS used to require: `FeatureBase`, `IdentityFeature`, `DirectFeature`, `AggregationFeature`, and the relationship and aggregation types they hang off. FastDFS is a separate project and stays under Apache-2.0.

RelBench helpers are an extra: `pip install -e ".[relbench]"`.

## Library

```python
from hopkeeper import plan_directed, AggHopSession, compute_features

planned = plan_directed(bundle, agg_hop=2, max_nest=2)

with AggHopSession(rdb, key_mappings, entity_table="users", agg_hop=2, max_nest=2) as session:
    train_x = session.compute(train_df)
    val_x = session.compute(val_df)
```

`compute_features` is the RelBench entry. It builds the database, optionally joins the past-label history table, plans at `max_hop`, and returns the columns whose hop is at most `depth`. `compute_collector_features` is the same function.

`DEFAULT_AGGS` is `max`, `min`, `n_unique`, and `mode`. `STANDARD_AGGS` adds `mean`, `std`, and `count`.

```bash
python scripts/count_agg_hop.py --dataset rel-f1 --task driver-top3 --hop 2
python scripts/run_agg_hop_dfs.py --dataset rel-f1 --task driver-top3 --hop 2 --max-nest 2 --plan-only
```

Set `RELBENCH_CACHE_DIR` before those commands.

## Tests

```bash
pytest
```

`tests/test_target_history.py::test_study_outcome_plans_history_feats` is marked `slow` and needs the rel-trial database. The execution tests need the FastDFS `hopkeeper` branch on `PYTHONPATH` or installed.
