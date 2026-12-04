"""Plan, run, and summarize the four-dataset MADRDIF evaluation."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from zipfile import BadZipFile

from madrdif import MODEL_VARIANTS


ROOT = Path(__file__).resolve().parent
DATASETS = {"metr": "METR-LA", "pemsbay": "PEMS-BAY", "pems04": "PEMS04", "pems08": "PEMS08"}
METRICS = ("mae", "rmse", "mape")


def read_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def write_json(file, value):
    temporary = file.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(file)


def build_plan(args):
    plan = []
    for dataset in dict.fromkeys(args.datasets):
        for variant in dict.fromkeys(args.variants):
            cfg_path = ROOT / "configs" / "benchmark_configs" / f"{dataset}_{variant}.json"
            cfg = read_json(cfg_path)
            if cfg["dataset"] != dataset or cfg["paper_variant"] != variant:
                raise ValueError(f"Invalid dataset or variant in {cfg_path}")
            for seed in dict.fromkeys(args.seeds):
                plan.append({
                    "dataset": dataset,
                    "variant": variant,
                    "seed": seed,
                    "epochs": cfg["epochs"],
                    "config": cfg_path.relative_to(ROOT).as_posix(),
                    "run": f"{dataset}_{variant}_seed{seed}",
                })
    return plan


def measure_run(run_dir, run):
    import numpy as np

    config = read_json(run_dir / "effective_config.json")["config"]
    signature = (config["dataset"], config["paper_variant"], config["seed"], config["epochs"])
    expected = (run["dataset"], run["variant"], run["seed"], run["epochs"])
    if signature != expected:
        raise ValueError(f"Effective configuration {signature} differs from suite plan {expected}")
    dataset = run["dataset"]
    run_id = config["output_id"]
    checkpoint = run_dir / "model" / dataset / f"best_model{run_id}.pt"
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise ValueError("Checkpoint is missing or empty")
    prediction_path = run_dir / "result_best" / dataset / f"{run_id}result.npz"
    with np.load(run_dir / "data" / dataset / "testnode.npz", allow_pickle=False) as splits:
        expected_nodes = np.sort(splits[f'arr_{run["seed"] - 1}'].astype(np.int64))
    with np.load(prediction_path, allow_pickle=False) as result:
        prediction, truth = result["pred"], result["truth"]
        nodes = np.sort(result["unknow_set"].astype(np.int64))
        if prediction.ndim != 2 or prediction.shape != truth.shape:
            raise ValueError("Prediction and ground truth must have matching time-by-node shapes")
        if not np.array_equal(nodes, expected_nodes) or len(nodes) != config["n_u"]:
            raise ValueError("Saved test nodes do not match the requested holdout split")
        target = truth[:, nodes]
        estimate = prediction[:, nodes]
        valid = np.isfinite(target) & (target != 0)
        if not valid.any() or not np.isfinite(estimate[valid]).all():
            raise ValueError("Missing valid ground truth or non-finite predictions")
        observed_truth = target[valid].astype(np.float64)
        error = estimate[valid].astype(np.float64) - observed_truth
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "mape": float((np.abs(error) / (observed_truth + 1e-5)).mean()),
        "n_test": int(len(error)),
    }


def result_row(suite, run):
    row = {"dataset": DATASETS[run["dataset"]], "variant": run["variant"],
           "seed": run["seed"], "run": run["run"]}
    run_dir = suite / run["run"]
    exit_status = run_dir / "exit_status.json"
    if run.get("launcher_exit", 0) != 0:
        return {**row, "status": "failed", "detail": f"Launcher exit {run['launcher_exit']}"}
    if not exit_status.is_file():
        return {**row, "status": "incomplete" if run_dir.exists() else "pending"}
    try:
        if read_json(exit_status)["returncode"] != 0:
            return {**row, "status": "failed", "detail": "Training process failed"}
        return {**row, "status": "completed", **measure_run(run_dir, run)}
    except (OSError, ValueError, KeyError, IndexError, EOFError, BadZipFile) as error:
        return {**row, "status": "invalid_output", "detail": str(error)}


def write_csv(file, columns, rows):
    temporary = file.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(file)


def summarize(suite, plan):
    rows = [result_row(suite, run) for run in plan]
    write_csv(suite / "per_run.csv",
              ["dataset", "variant", "seed", "status", *METRICS, "n_test", "run", "detail"], rows)
    groups = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["variant"]), []).append(row)
    overview = []
    for (dataset, variant), requested in groups.items():
        completed = [row for row in requested if row["status"] == "completed"]
        item = {"dataset": dataset, "variant": variant, "planned_runs": len(requested),
                "completed_runs": len(completed)}
        if len(completed) == len(requested):
            for metric in METRICS:
                values = [row[metric] for row in completed]
                item[f"{metric}_mean"] = mean(values)
                if len(values) > 1:
                    item[f"{metric}_sample_std"] = stdev(values)
        overview.append(item)
    score_columns = [f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "sample_std")]
    write_csv(suite / "summary.csv", ["dataset", "variant", "planned_runs", "completed_runs", *score_columns],
              overview)
    return all(row["status"] == "completed" for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--variants", nargs="+", choices=MODEL_VARIANTS, default=["full"])
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(1, 11), default=[1])
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Start real training")
    mode.add_argument("--summarize", type=Path, metavar="SUITE_DIR", help="Recompute the CSVs for an existing suite")
    args = parser.parse_args()

    if args.summarize:
        suite = args.summarize.resolve()
        complete = summarize(suite, read_json(suite / "plan.json"))
        print(f"Refreshed {suite / 'summary.csv'}. All runs completed: {complete}")
        return

    plan = build_plan(args)
    if not args.execute:
        for run in plan:
            print(f"{DATASETS[run['dataset']]:9}  {run['variant']:8}  seed={run['seed']:<2}  "
                  f"max_epochs={run['epochs']}  planned")
        print(f"{len(plan)} planned run(s). Add --execute to train.")
        return

    suite = args.output_root.resolve() / f"four_datasets_{datetime.now():%Y%m%d_%H%M%S_%f}"
    suite.mkdir(parents=True, exist_ok=False)
    print(f"Suite output: {suite}", flush=True)
    write_json(suite / "plan.json", plan)
    summarize(suite, plan)
    for run in plan:
        print(f"\n{DATASETS[run['dataset']]} / {run['variant']} / seed {run['seed']}", flush=True)
        command = [
            sys.executable, str(ROOT / "run_single_experiment.py"),
            "--config", run["config"], "--seed", str(run["seed"]), "--gpu", str(args.gpu),
            "--data-root", str(args.data_root.resolve()), "--run-dir", str(suite / run["run"]), "--execute",
        ]
        run["launcher_exit"] = subprocess.run(command, cwd=ROOT).returncode
        write_json(suite / "plan.json", plan)
        complete = summarize(suite, plan)
    print(f"Summary: {suite / 'summary.csv'}")
    if not complete:
        raise SystemExit("Some runs failed or have incomplete outputs. See per_run.csv and the logs.")


if __name__ == "__main__":
    main()
