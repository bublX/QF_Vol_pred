"""Подготовить данные для статической панели из экспериментов на 5-минутных барах."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from source.config import load_config
from source.run import run
from source.utils.metrics import MetricsCalculator

ROOT = Path(__file__).resolve().parents[1]
DEMO_EXPERIMENTS = {
    "har_5m": "HAR",
    "xgb_5m": "XGBoost",
    "rf_5m": "Random Forest",
    "lgbm_5m": "LightGBM",
}


def export_data() -> Path:
    """Запустить эксперименты и сохранить общий тестовый период в JSON."""
    experiments = []
    tables = []
    with TemporaryDirectory(prefix="qf-web-results-") as workdir:
        scratch = Path(workdir)
        for preset, label in DEMO_EXPERIMENTS.items():
            preset_path = f"configs/{preset}.yaml"
            config = load_config(ROOT / preset_path)
            model = config.model.name
            assert model is not None
            config = replace(config, output=replace(config.output, reports_dir=str(scratch)))
            predictions_path = scratch / f"{preset}_predictions.csv"
            run(config, predictions_path=predictions_path)
            predictions = pd.read_csv(predictions_path)
            tables.append(predictions.rename(columns={"prediction": model}))
            experiments.append({
                "id": model,
                "label": label,
                "preset": preset_path,
                "barMinutes": config.data.interval,
                "trainEnd": config.split.train_end,
                "validationEnd": config.split.valid_end,
                "refit": config.split.use_validation and config.split.refit,
            })

    date_keys = ["ticker", "feature_date", "target_date"]
    common = tables[0]
    for table in tables[1:]:
        common = common.merge(
            table,
            on=date_keys,
            how="inner",
            validate="one_to_one",
            suffixes=("", "_other"),
        )
        if not common["actual"].eq(common.pop("actual_other")).all():
            raise ValueError("Фактические значения экспериментов различаются")
    if common.empty:
        raise ValueError("У экспериментов нет общих тестовых наблюдений")

    ticker_results = {}
    metrics = MetricsCalculator(["RMSE", "QLIKE"])
    for ticker, rows in common.sort_values("target_date").groupby("ticker"):
        ticker_results[ticker] = {
            "metrics": {
                exp["id"]: metrics.calculate(rows["actual"].values, rows[exp["id"]].values)
                for exp in experiments
            },
            "points": rows.drop(columns="ticker").rename(
                columns={"feature_date": "featureDate", "target_date": "date"},
            ).to_dict(orient="records"),
        }

    output = ROOT / "web/public/data/backtests.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as workdir:
        draft = Path(workdir) / output.name
        with draft.open("w", encoding="utf-8") as file:
            json.dump(
                {"experiments": experiments, "tickers": ticker_results},
                file,
                separators=(",", ":"),
                allow_nan=False,
            )
        draft.replace(output)
    return output


if __name__ == "__main__":
    print(export_data())
