#!/usr/bin/env python3
"""
MLOps Batch Pipeline — run.py

A minimal, production-quality batch pipeline that:
  1. Reads configuration from a YAML file.
  2. Loads and validates a CSV dataset.
  3. Computes a rolling mean on the 'close' column.
  4. Generates a binary trading signal.
  5. Writes structured metrics (JSON) and detailed logs.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def setup_logging(log_file: Path) -> logging.Logger:
    """Configure root logger to write to both *log_file* and stderr.

    Args:
        log_file: Destination path for the log file.

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    # Avoid duplicate handlers if the logger is initialized multiple times
    if logger.hasHandlers():    
        logger.handlers.clear()
    
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler — captures everything
    fh = logging.FileHandler(str(log_file), mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Stream handler — console output
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_config(config_path: Path, logger: logging.Logger) -> Dict[str, Any]:
    """Load and validate the YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.
        logger: Logger instance.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If *config_path* does not exist.
        ValueError: If required keys are missing or YAML is malformed.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        try:
            config = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ValueError(f"Malformed YAML in {config_path}: {exc}") from exc

    if config is None or not isinstance(config, dict):
        raise ValueError(f"Configuration file is empty or not a mapping: {config_path}")

    # Validate required fields
    required_keys = ("seed", "window", "version")
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"Missing required config keys: {', '.join(missing)}")

    logger.info("Configuration loaded: %s", config)
    return config


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def load_dataset(input_path: Path, logger: logging.Logger) -> pd.DataFrame:
    """Read and validate the input CSV dataset.

    Args:
        input_path: Path to the CSV file.
        logger: Logger instance.

    Returns:
        Validated :class:`pandas.DataFrame`.

    Raises:
        FileNotFoundError: If *input_path* does not exist.
        ValueError: If the file is empty, not valid CSV, or missing the
            required ``close`` column.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input data file not found: {input_path}")

    # Check for empty file
    if input_path.stat().st_size == 0:
        raise ValueError(f"Input data file is empty: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except pd.errors.ParserError as exc:
        raise ValueError(f"Invalid CSV format in {input_path}: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Unable to read {input_path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Dataset has no rows: {input_path}")

    if "close" not in df.columns:
        raise ValueError("Missing 'close' column in dataset")

    logger.info("Dataset loaded successfully — %d rows", len(df))
    logger.debug("Columns: %s", list(df.columns))
    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(
    df: pd.DataFrame,
    window: int,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Add ``rolling_mean`` and ``signal`` columns to *df*.

    * ``rolling_mean`` — rolling mean of ``close`` with the given *window*.
    * ``signal`` — 1 where ``close > rolling_mean``, else 0.

    NaN values are allowed in the first ``window - 1`` rows.

    Args:
        df: Input DataFrame (must contain a ``close`` column).
        window: Rolling window size.
        logger: Logger instance.

    Returns:
        DataFrame with new columns appended.
    """
    df = df.copy()

    df["rolling_mean"] = df["close"].rolling(window).mean()
    logger.info("Rolling mean computed (window=%d)", window)

    df["signal"] = (df["close"] > df["rolling_mean"]).astype(int)
    logger.info("Signal generation completed")

    return df


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def write_metrics(
    output_path: Path,
    payload: Dict[str, Any],
    logger: logging.Logger,
) -> None:
    """Persist *payload* as formatted JSON to *output_path*.

    Args:
        output_path: Destination path for the metrics file.
        payload: Dictionary to serialise.
        logger: Logger instance.
    """
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    logger.info("Metrics written to %s", output_path)


def build_success_metrics(
    version: str,
    rows_processed: int,
    signal_rate: float,
    latency_ms: int,
    seed: int,
) -> Dict[str, Any]:
    """Construct the success metrics dictionary.

    Args:
        version: Pipeline version string.
        rows_processed: Number of rows in the dataset.
        signal_rate: Fraction of rows where ``signal == 1``.
        latency_ms: Total pipeline runtime in milliseconds.
        seed: Random seed used for reproducibility.

    Returns:
        Metrics dictionary ready for JSON serialisation.
    """
    return {
        "version": version,
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": round(signal_rate, 4),
        "latency_ms": latency_ms,
        "seed": seed,
        "status": "success",
    }


def build_error_metrics(
    version: str,
    error_message: str,
) -> Dict[str, Any]:
    """Construct the error metrics dictionary.

    Args:
        version: Pipeline version string (may be a fallback default).
        error_message: Human-readable description of the failure.

    Returns:
        Metrics dictionary ready for JSON serialisation.
    """
    return {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(
        description="MLOps batch pipeline — rolling-mean signal generator",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to the input CSV data file",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Path to write the output metrics JSON",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        required=True,
        help="Path to write the pipeline log",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry-point for the MLOps batch pipeline."""
    args = parse_args()

    # Set up logging first so that even early failures are captured.
    logger = setup_logging(args.log_file)

    # Default version used when config cannot be loaded.
    version: str = "unknown"

    try:
        logger.info("=" * 60)
        logger.info("Job started")
        logger.info("=" * 60)

        start_time = time.time()

        # --- Configuration ---------------------------------------------------
        config = load_config(args.config, logger)
        version = config["version"]
        seed: int = config["seed"]
        window: int = config["window"]

        logger.info("Validation success — configuration is valid")

        # --- Reproducibility -------------------------------------------------
        np.random.seed(seed)
        logger.debug("NumPy random seed set to %d", seed)

        # --- Dataset ---------------------------------------------------------
        df = load_dataset(args.input, logger)
        logger.info("Number of rows: %d", len(df))

        # --- Processing ------------------------------------------------------
        df = compute_rolling_mean(df, window, logger)

        # --- Metrics ----------------------------------------------------------
        elapsed_ms = int((time.time() - start_time) * 1000)
        rows_processed = len(df)
        signal_rate = float(df["signal"].mean())

        metrics = build_success_metrics(
            version=version,
            rows_processed=rows_processed,
            signal_rate=signal_rate,
            latency_ms=elapsed_ms,
            seed=seed,
        )
        
        write_metrics(args.output, metrics, logger)

        print(json.dumps(metrics, indent=2))
        logger.info("Job completed — status=success")

    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)

        # Always write metrics, even on failure.
        error_metrics = build_error_metrics(
            version=version,
            error_message=str(exc),
        )
        write_metrics(args.output, error_metrics, logger)
        print(json.dumps(error_metrics, indent=2))

        logger.info("Job completed — status=error")
        sys.exit(1)


if __name__ == "__main__":
    main()
