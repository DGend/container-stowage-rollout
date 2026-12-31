# Thresholded rollout for container stowage: code and results

Experiments compare loading rules, learned policies, and rollout with and without a standard-error threshold.

## Setup
1. Python 3.10, then `pip install -r requirements.txt`.
2. Get the stowage planning benchmark of Larsen and Pacino from its authors (CC0 1.0). It is not included here.
3. `export STOWAGE_BENCHMARK=/path/to/benchmark` (the folder with `vessel_data/` and `container_instances/`).
4. For `p48_confirm.py` and `p50_costrule_dtu.py`, also get the master planning benchmark of Pacino from its authors, and
   `export STOWAGE_MASTERPLANNING=/path/to/benchmark` (the folder with `Instances/`). It is not included here either.

## Run
Every script writes to `PWW_RESULT_DIR`. Use a new folder, so that the published results stay untouched.

    cd src
    PWW_RESULT_DIR=/tmp/out python p43_rule2x4.py
    python p39_scale.py selftest

| Result folder | Script | Content |
|---|---|---|
| `exp-040-relearn` | `p33_relearn.py` | models, metrics, per instance |
| `exp-042-samelook` | `p35_samelook.py` | metrics, per instance |
| `exp-043-bestbase` | `p36_bestbase.py` | metrics, per instance |
| `exp-044-confirm` | `p37_confirm.py` | metrics, per instance |
| `exp-045-robust044` | `p38_robust044.py` | metrics |
| `exp-046-scale` | `p39_scale.py` | metrics, per instance |
| `exp-047-robust046` | `p40_robust046.py` | metrics |
| `exp-048-samples` | `p41_samples.py` | metrics, per instance |
| `exp-049-traintime` | `p42_traintime.py` | metrics |
| `exp-050-rule2x4` | `p43_rule2x4.py` | metrics |
| `exp-051-costrule` | `p44_costrule.py` | metrics |
| `exp-052-tint` | `p45_tint.py` | metrics |
| `exp-053-soft044` | `p46_soft044.py` | metrics |
| `exp-055-dtu-confirm` | `p48_confirm.py` | metrics, per instance |
| `exp-056-robust055` | `p49_robust055.py` | metrics |
| `exp-057-costrule-dtu` | `p50_costrule_dtu.py` | metrics, per instance |

`metrics.json` holds the reported values, `raw.json` the values per instance, and `run.json` the command and exit code of the original run.
`registered/` holds the criteria written before the experiments, in Korean. Experiments without a file there were not registered.
Seeds are constants in the scripts. Two absolute paths were replaced for this release, and `pww_data.py` is a small stand-in for the authors' data lookup.

## License
MIT License, see `LICENSE`.
The two benchmarks are not part of this release and keep their own licenses. That of Larsen and Pacino is CC0 1.0.
