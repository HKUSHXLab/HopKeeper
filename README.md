# HopKeeper

Following motivations in [Xu et al. (2026)](https://arxiv.org/abs/2602.13697), we formulate feature generation as simple message passing on a suitable parameter-free graph neural network (GNN) (or meta-path GNN) specified separately column-by-column along with associated PF-FK relations. Features so-obtained are concatenated in a manner reminiscent of the [JKNet GNN architecture](https://arxiv.org/pdf/1806.03536).  Notable aspects of this revised implementation are as follows:

1. The generated representations are order-invariant, which facilitates reproducibility and increases robustness across different integration settings or environments.
2. A complete set of features is generated that includes all composite paths involving both aggregations and direct passage.   While the total cardinality may end up being larger relative to the original FeatureTools, the constituent features can be reduced with more transparent/systematic rules as necessary.  For example, we explicitly remove duplicate features that may be generated within overlapping meta-paths of different lengths (without breaking traversal invariance).  And for non-redundant cases, we can optionally subsample features at higher hops within each member of a commonly-used TFM ensemble (otherwise, as a default many TFMs uniformly sample across all columns). We also remark that the cost of this process is negligible, since arbitration of any such rules need only be conducted at the cheap descriptor level, not when FastDFS subsequently materializes the actual features themselves.
3. The traversal budget (`max_hop`) is defined as the maximum number of hops over PK-FK pairs allowed from the root/target table to any other table serving as RDB context.  This makes it clear from the RDB schema which tables will be reached.

## Install

```bash
pip install -e ".[dev]"
```

Planning does not need anything else. Computing a matrix needs [FastDFS](https://github.com/HKUSHXLab/fastdfs) on the [`feat/flexible-feature-generator`](https://github.com/HKUSHXLab/fastdfs/tree/feat/flexible-feature-generator) branch, installed with `pip install -e /path/to/fastdfs`. That branch will be merged into FastDFS main. It compiles the feature objects in `hopkeeper/ft_types.py` with `rf2sql`. FastDFS is a separate project and stays under Apache-2.0.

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

`DEFAULT_AGGS` is `max`, `min`, `num_unique`, and `mode`. `STANDARD_AGGS` adds `mean`, `std`, and `count`. `sum` is available when requested and applies to numeric columns. `all`, `any`, `num_true`, and `percent_true` are available when requested and apply to boolean columns.

```bash
python scripts/count_agg_hop.py --dataset rel-f1 --task driver-top3 --hop 2
python scripts/run_agg_hop_dfs.py --dataset rel-f1 --task driver-top3 --hop 2 --max-nest 2 --plan-only
```

Set `RELBENCH_CACHE_DIR` before those commands.

## Tests

```bash
pytest
```

`tests/test_target_history.py::test_study_outcome_plans_history_feats` is marked `slow` and needs the rel-trial database. The execution tests need FastDFS `feat/flexible-feature-generator` on `PYTHONPATH` or installed.
