"""Command-line entry point.

uv run claims-freq train        # fit constant, GLM and LightGBM; save to models/
uv run claims-freq evaluate     # score saved models on the test set -> reports/results.csv
uv run claims-freq experiment   # subsampling experiment (add --quick for a 1-minute run)
uv run claims-freq interpret    # SHAP, partial dependence, GLM relativities
uv run claims-freq fairness     # geography ablation and proxy analysis
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from claims_freq.config import load_config
from claims_freq.data import clean, load_raw, split
from claims_freq.model import FitResult, fit_dummy, fit_glm

MODEL_FILES = {"Constant mean": "dummy", "Poisson GLM": "glm", "LightGBM (tuned)": "lgbm"}


def train_models(train: pd.DataFrame, glm_alpha: float, lgbm_params: dict) -> list[FitResult]:
    """Fit the three models the project ships: constant baseline, GLM and tuned LightGBM."""
    from claims_freq.gbm import fit_lgbm

    return [fit_dummy(train), fit_glm(train, alpha=glm_alpha), fit_lgbm(train, lgbm_params)]


def save_models(results: list[FitResult], models_dir: Path) -> None:
    """One joblib file per model, holding the model and its training time."""
    models_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        joblib.dump(
            {"name": r.name, "model": r.model, "train_seconds": r.train_seconds},
            models_dir / f"{MODEL_FILES[r.name]}.joblib",
        )


def load_models(models_dir: Path) -> list[FitResult]:
    """Inverse of save_models, in the fixed order constant, GLM, LightGBM."""
    out = []
    for name, stem in MODEL_FILES.items():
        bundle = joblib.load(models_dir / f"{stem}.joblib")
        out.append(FitResult(name, bundle["model"], bundle["train_seconds"]))
    return out


def _data(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    return split(clean(load_raw()), test_size=config["test_size"], seed=config["seed"])


def cmd_train(config: dict, args: argparse.Namespace) -> None:
    train, _ = _data(config)
    params = json.loads(config["paths"]["lgbm_params"].read_text())
    results = train_models(train, config["glm"]["alpha"], params)
    save_models(results, config["paths"]["models_dir"])
    for r in results:
        print(f"{r.name:<18} trained in {r.train_seconds:5.1f} s")
    print(f"Saved models to {config['paths']['models_dir']}")


def cmd_evaluate(config: dict, args: argparse.Namespace) -> None:
    from claims_freq.evaluate import results_table

    train, test = _data(config)
    table = results_table(load_models(config["paths"]["models_dir"]), train, test)
    print(table.round(4).to_string())
    out = config["paths"]["reports_dir"] / "results_saved_models.csv"
    table.round(6).to_csv(out)
    print(f"Saved {out}")


def cmd_experiment(config: dict, args: argparse.Namespace) -> None:
    from claims_freq.subsample import run_experiment, summarise

    exp = config["experiment"]
    fractions, seeds = (exp["fractions"], exp["seeds"])
    if args.quick:
        fractions, seeds = [0.01, 0.05], [0]
    train, test = _data(config)
    params = json.loads(config["paths"]["lgbm_params"].read_text())
    runs = run_experiment(train, test, params, fractions, exp["methods"], seeds)
    print(summarise(runs)[["test_gini_mean", "test_deviance_mean"]].round(4).to_string())


def main(argv: list[str] | None = None) -> None:
    """Parse the sub-command and run it."""
    parser = argparse.ArgumentParser(prog="claims-freq", description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="fit and save models")
    sub.add_parser("evaluate", help="score saved models on the test set")
    exp = sub.add_parser("experiment", help="subsampling experiment")
    exp.add_argument("--quick", action="store_true", help="2 fractions, 1 seed")
    sub.add_parser("interpret", help="SHAP and partial dependence")
    sub.add_parser("fairness", help="geography ablation")
    sub.add_parser("app", help="interactive demo in the browser")
    args = parser.parse_args(argv)
    config = load_config(args.config) if args.config else load_config()

    if args.command == "interpret":
        from claims_freq.interpret import main as run

        return run()
    if args.command == "app":
        import subprocess
        import sys

        app = Path(__file__).with_name("app.py")
        return subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], check=False)
    if args.command == "fairness":
        from claims_freq.fairness import main as run

        return run()
    {"train": cmd_train, "evaluate": cmd_evaluate, "experiment": cmd_experiment}[args.command](
        config, args
    )


if __name__ == "__main__":
    main()
