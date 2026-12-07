import argparse
import sys
from pathlib import Path

import pandas as pd

from source.config import Config, load_config
from source.data_processors.data_loader import DataLoader
from source.data_processors.data_processor import DataProcessor
from source.data_processors.dataset_preparer import DatasetPreparer
from source.data_processors.steps.registry import (
    get_step,
    get_price_step,
    get_returns_calculator,
)
from source.features.data_splitter import DataSplitter
from source.features.features_engineering import FeatureEngineer
from source.models.registry import get_model
from source.utils.logger import Logger
from source.utils.metrics import MetricsCalculator

COMMAND = "uv run python main.py --config <конфиг>"
BUNDLED_RAW_CSV = Path(__file__).resolve().parents[1] / "data/raw/prices_1m_2014_2025.csv"
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def _raw_data_hint(raw_path: Path, archive_path: str | None) -> str | None:
    """Вернуть команду для получения отсутствующего CSV."""
    try:
        with raw_path.open("rb") as file:
            if file.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
                return "git lfs pull"
    except FileNotFoundError:
        if raw_path.resolve() == BUNDLED_RAW_CSV:
            return "git lfs pull"
        stage = "prepare" if archive_path is not None else "load"
        return f"{COMMAND} --stage {stage}"
    return None


def _require_raw_data(raw_path: Path, archive_path: str | None) -> None:
    """Проверить наличие CSV перед чтением цен."""
    if hint := _raw_data_hint(raw_path, archive_path):
        raise FileNotFoundError(f"Нет сырых данных: {raw_path}. Выполните: {hint}")


def prepare(config: Config) -> None:
    """
    Проверить CSV или распаковать настроенный локальный архив.

    Parameters
    ----------
    config : Config
        Конфиг эксперимента
    """
    data_cfg = config.data
    raw_path = Path(data_cfg.raw_dir) / data_cfg.raw_file
    if data_cfg.archive_path is None or raw_path.resolve() == BUNDLED_RAW_CSV:
        _require_raw_data(raw_path, data_cfg.archive_path)
    preparer = DatasetPreparer(
        archive_path=data_cfg.archive_path,
        output_path=raw_path,
        tickers=data_cfg.tickers,
    )
    path = preparer.prepare()
    logger = Logger("DatasetPreparer")
    logger.success(f"Данные готовы: {path}")


def load(config: Config) -> None:
    """
    Загрузить цены с MOEX и сохранить в {data.raw_dir}/{data.raw_file}.

    Parameters
    ----------
    config : Config
        Конфиг эксперимента

    Notes
    -----
    Делает сетевые запросы к MOEX ISS API, может занять много времени.
    """

    data_cfg = config.data
    raw_path = Path(data_cfg.raw_dir) / data_cfg.raw_file
    if raw_path.resolve() == BUNDLED_RAW_CSV:
        raise FileExistsError(
            f"Путь {raw_path} зарезервирован для набора из Git LFS. "
            "Укажите отдельный data.raw_dir или data.raw_file для загрузки."
        )
    loader = DataLoader(
        tickers=data_cfg.tickers,
        start_year=data_cfg.start_year,
        end_year=data_cfg.end_year,
        interval=data_cfg.source_interval,
        delay=data_cfg.delay,
        save_dir=data_cfg.raw_dir,
        filename=data_cfg.raw_file,
        base_url=data_cfg.base_url,
    )
    loader.load_all(save_individual=True)


def process(config: Config) -> None:
    """
    Очистить сырые цены и рассчитать RV, результат в {processing.processed_dir}.

    Parameters
    ----------
    config : Config
        Конфиг эксперимента

    Raises
    ------
    FileNotFoundError
        Если нет файла с сырыми ценами
    """

    raw_path = Path(config.data.raw_dir) / config.data.raw_file
    _require_raw_data(raw_path, config.data.archive_path)

    proc_cfg = config.processing
    steps = [get_step(item["name"], item.get("params")) for item in proc_cfg.steps]
    price_steps = [
        get_price_step(item["name"], item.get("params"))
        for item in proc_cfg.price_steps
    ]
    returns_calculator = get_returns_calculator(
        proc_cfg.returns["name"], proc_cfg.returns.get("params")
    )
    processor = DataProcessor(
        input_dir=config.data.raw_dir,
        output_dir=proc_cfg.processed_dir,
        min_day_coverage=proc_cfg.min_day_coverage,
        min_bar_coverage=proc_cfg.min_bar_coverage,
        source_interval=config.data.source_interval,
        interval=config.data.interval,
        session_start=proc_cfg.session_start,
        session_end=proc_cfg.session_end,
        steps=steps,
        price_steps=price_steps,
        returns_calculator=returns_calculator,
    )

    processor.process_all(config.data.raw_file)


def run(config: Config, *, predictions_path: Path | None = None) -> pd.DataFrame:
    """
    Обучить модель для каждого тикера и сохранить метрики на тесте.

    Parameters
    ----------
    config : Config
        Конфиг эксперимента
    predictions_path : Path | None
        Необязательный CSV с датами, фактическими значениями и прогнозами теста

    Returns
    -------
    pd.DataFrame
        Таблица метрик: колонка Ticker и по колонке на метрику

    Notes
    -----
    Результаты сохраняются в {output.reports_dir}/{output.name}_results.csv,
    если output.name не задан, используется model.name.

    Raises
    ------
    FileNotFoundError
        Если нет {processing.processed_dir}/rv_matrix.csv
    """

    rv_path = Path(config.processing.processed_dir) / "rv_matrix.csv"
    if not rv_path.exists():
        raw_path = Path(config.data.raw_dir) / config.data.raw_file
        hint = f"{COMMAND} --stage process"
        if raw_hint := _raw_data_hint(raw_path, config.data.archive_path):
            hint = f"{raw_hint}, затем {hint}"
        raise FileNotFoundError(
            f"Нет обработанных данных: {rv_path}. Сначала выполните: {hint}"
        )

    model_name = config.model.name
    assert model_name is not None
    name = config.output.name or model_name
    logger = Logger(f"Train{name.upper()}")
    logger.info(f"Обучение {config.model.name}")

    tickers = config.data.tickers
    rv_matrix = pd.read_csv(rv_path)

    features_cfg = config.features
    engineer = FeatureEngineer(
        num_lags=features_cfg.num_lags,
        windows=features_cfg.windows,
        ma_windows=features_cfg.ma_windows,
        vol_ratio_windows=features_cfg.vol_ratio_windows,
        momentum_window=features_cfg.momentum_window,
        rsi_window=features_cfg.rsi_window,
    )
    if features_cfg.feature_set == "har":
        features = engineer.create_har_features(rv_matrix, tickers)
    else:
        features = engineer.create_features(rv_matrix)
    targets = engineer.create_targets(rv_matrix, tickers)

    df = engineer.merge_features_targets(features, targets)

    splitter = DataSplitter(
        train_end=config.split.train_end, valid_end=config.split.valid_end
    )
    splits = splitter.split_all(df, tickers, use_validation=config.split.use_validation)

    metrics = [metric.upper() for metric in config.evaluation.metrics]
    calculator = MetricsCalculator(metrics)
    y_true_dict = {}
    y_pred_dict = {}
    predictions = []

    for ticker, (X_train, X_valid, X_test, y_train, y_valid, y_test) in splits.items():
        model = get_model(model_name, config.model.params)
        logger.step("Train", f"{model.name} для {ticker}")

        if config.split.use_validation:
            model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
            if config.split.refit:
                n_trees = model.best_n_estimators
                logger.info(
                    f"{ticker}: early_stopping - {n_trees} деревьев, refit на train + valid"
                )
                params = {**config.model.params, "n_estimators": n_trees}
                model = get_model(model_name, params)
                model.fit(pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid]))
        else:
            model.fit(X_train, y_train)

        y_true_dict[ticker] = y_test.values
        y_pred_dict[ticker] = model.predict(X_test)

        if predictions_path is not None:
            predictions.append(
                pd.DataFrame({
                    "ticker": ticker,
                    "feature_date": df.loc[y_test.index, "date"],
                    "actual": y_true_dict[ticker],
                    "prediction": y_pred_dict[ticker],
                })
            )

        logger.success(f"{ticker}: обучено")

    results = calculator.calculate_all(y_true_dict, y_pred_dict)

    df_results = pd.DataFrame(
        [
            {
                "Ticker": ticker,
                **{metric: results[ticker][metric] for metric in metrics},
            }
            for ticker in tickers
        ]
    )
    logger.info(f"Метрики по тикерам:\n{df_results.round(3)}")
    logger.info(f"Средние метрики:\n{df_results[metrics].mean().round(3)}")

    reports_dir = Path(config.output.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(reports_dir / f"{name}_results.csv", index=False)

    summary_path = reports_dir / "mean_metrics.csv"
    summary = pd.DataFrame([{
        "Experiment": name,
        "Model": model_name,
        "Interval": config.data.interval,
        **df_results[metrics].mean().to_dict(),
    }])

    if summary_path.exists():
        previous = pd.read_csv(summary_path)
        previous = previous.loc[previous["Experiment"] != name]
        summary = pd.concat([previous, summary], ignore_index=True)

    summary.to_csv(summary_path, index=False)

    if predictions_path is not None:
        forecast_table = pd.concat(predictions, ignore_index=True)
        dates = rv_matrix["date"]
        next_dates = dates.shift(-1).set_axis(dates)
        forecast_table.insert(
            2, "target_date", forecast_table["feature_date"].map(next_dates)
        )
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        forecast_table.to_csv(predictions_path, index=False)

    logger.success(f"Результаты сохранены: {reports_dir / f'{name}_results.csv'}")

    return df_results


def main() -> None:
    """
    Точка входа (вызывается из main.py): uv run python main.py --config configs/<name>.yaml [--stage ...]

    Этапы: prepare — проверка CSV или распаковка локального ZIP, load — загрузка с MOEX,
    process — обработка цен и расчёт RV, train — обучение (по умолчанию).
    """

    parser = argparse.ArgumentParser(
        description="Пайплайн прогнозирования RV по YAML-конфигу"
    )
    parser.add_argument(
        "--config", required=True, help="Путь к YAML-конфигу эксперимента"
    )
    parser.add_argument(
        "--stage",
        choices=["prepare", "load", "process", "train"],
        default="train",
        help="Этап пайплайна (по умолчанию train)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    stages = {"prepare": prepare, "load": load, "process": process, "train": run}
    try:
        stages[args.stage](config)
    except (FileNotFoundError, FileExistsError) as error:
        sys.exit(f"Ошибка: {error}")


if __name__ == "__main__":
    main()
