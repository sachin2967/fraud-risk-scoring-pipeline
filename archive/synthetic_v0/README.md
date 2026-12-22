# Early synthetic version (not used)

The first version of this project used generated transactions and a LightGBM plus
Isolation Forest model. It was replaced by the benchmark on real card transactions in
[`scripts/evaluate_openml_benchmark.py`](../../scripts/evaluate_openml_benchmark.py).

Nothing in the API, dashboard or notebook uses this code. It is kept for reference, with
its tests:

```bash
python -m pytest archive
```
