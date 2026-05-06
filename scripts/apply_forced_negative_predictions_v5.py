#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from affordance_forced_negative_utils import (
    AFFORDANCES,
    FORCED_NEGATIVE_LABEL,
    load_forced_negative_classes,
    make_prediction,
    parse_messages,
)
from eval_affordance_metrics_v5 import evaluate_records, format_table, round_results


DEFAULT_SAVE_ROOT = Path("saves/qwen3-vl-32b-highlighted_images/forced-negative")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Combine model-only Qwen3-VL predictions with forced-negative predictions for "
            "high-confidence negative classes, then compute v5 affordance metrics."
        )
    )
    parser.add_argument(
        "--affordance",
        choices=(*AFFORDANCES, "all"),
        default="all",
        help="Affordance to process, or all three.",
    )
    parser.add_argument("--source-data-dir", default="data/highlighted_images_v5_fixed/data")
    parser.add_argument("--forced-negative-dir", default="data/forced-negative")
    parser.add_argument("--save-root", default=str(DEFAULT_SAVE_ROOT))
    parser.add_argument(
        "--prediction-path",
        help="Model-only generated_predictions.jsonl path. Only valid for a single affordance.",
    )
    parser.add_argument(
        "--output-path",
        help="Combined prediction JSONL path. Defaults to each affordance output dir, or all/generated_predictions_forced_negative.jsonl.",
    )
    parser.add_argument(
        "--metrics-output-path",
        help="Metrics JSON path. Defaults beside output-path.",
    )
    parser.add_argument("-r", "--round", dest="round_digits", type=int, default=4)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))

    return records


def iter_source_test_rows(source_data_dir: Path, affordance: str):
    for shard_path in sorted(source_data_dir.glob("test-*.parquet")):
        table = pq.read_table(shard_path, columns=["messages"])
        for row in table.to_pylist():
            messages = row["messages"]
            row_affordance, object_name, _ = parse_messages(messages)
            if row_affordance == affordance:
                yield messages, object_name


def combine_affordance_predictions(args: argparse.Namespace, affordance: str) -> tuple[list[dict[str, Any]], Path]:
    source_data_dir = Path(args.source_data_dir)
    forced_negative_dir = Path(args.forced_negative_dir)
    save_root = Path(args.save_root)
    forced_negative_classes = load_forced_negative_classes(forced_negative_dir, affordance)

    if args.prediction_path:
        if args.affordance == "all":
            raise ValueError("--prediction-path can only be used with a single --affordance.")
        prediction_path = Path(args.prediction_path)
    else:
        prediction_path = save_root / affordance / "lora" / "test_predict" / "generated_predictions.jsonl"

    model_predictions = load_jsonl(prediction_path)
    prediction_index = 0
    records: list[dict[str, Any]] = []
    forced_rows = 0
    model_rows = 0

    for messages, object_name in iter_source_test_rows(source_data_dir, affordance):
        label = messages[1]["content"]
        if object_name in forced_negative_classes:
            records.append(
                {
                    "prompt": messages[0]["content"],
                    "predict": make_prediction(affordance, FORCED_NEGATIVE_LABEL),
                    "label": label,
                }
            )
            forced_rows += 1
        else:
            if prediction_index >= len(model_predictions):
                raise ValueError(
                    f"{prediction_path} ended early for {affordance}: "
                    f"needed another non-forced test prediction after {prediction_index} rows."
                )

            records.append(model_predictions[prediction_index])
            prediction_index += 1
            model_rows += 1

    if prediction_index != len(model_predictions):
        raise ValueError(
            f"{prediction_path} has {len(model_predictions) - prediction_index} unused prediction row(s) for {affordance}."
        )

    if args.output_path and args.affordance != "all":
        output_path = Path(args.output_path)
    else:
        output_path = prediction_path.parent / "generated_predictions_forced_negative.jsonl"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"{affordance}: wrote {len(records)} full-test rows to {output_path} "
        f"({forced_rows} forced negative, {model_rows} model predictions)."
    )
    return records, output_path


def write_metrics(
    records: list[dict[str, Any]],
    input_path: Path,
    output_path: Path,
    round_digits: int,
) -> None:
    results, row_counts, invalid_predictions, total_rows = evaluate_records(records)
    rounded_results = round_results(results, round_digits)
    payload = {
        "input_file": str(input_path),
        "num_rows": total_rows,
        "num_rows_per_affordance": row_counts,
        "invalid_predictions": invalid_predictions,
        "round_digits": round_digits,
        "sit": rounded_results["sit"],
        "run": rounded_results["run"],
        "grasp": rounded_results["grasp"],
        "overall": rounded_results["overall"],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(format_table(rounded_results, input_path, round_digits))
    print(f"Saved metrics to: {output_path}")

    if invalid_predictions:
        print(
            f"Warning: treated {invalid_predictions} row(s) with missing or unparseable predictions as incorrect.",
            file=sys.stderr,
        )


def main() -> int:
    args = parse_args()
    if args.round_digits < 0:
        raise ValueError("--round must be >= 0")

    affordances = AFFORDANCES if args.affordance == "all" else (args.affordance,)
    all_records: list[dict[str, Any]] = []
    output_paths = []
    for affordance in affordances:
        records, output_path = combine_affordance_predictions(args, affordance)
        all_records.extend(records)
        output_paths.append(output_path)

    if args.affordance == "all":
        all_output_path = (
            Path(args.output_path)
            if args.output_path
            else Path(args.save_root) / "all" / "generated_predictions_forced_negative.jsonl"
        )
        all_output_path.parent.mkdir(parents=True, exist_ok=True)
        with all_output_path.open("w", encoding="utf-8") as handle:
            for record in all_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        metrics_output_path = (
            Path(args.metrics_output_path)
            if args.metrics_output_path
            else all_output_path.parent / "affordance_metrics_v5_forced_negative.json"
        )
        write_metrics(all_records, all_output_path, metrics_output_path, args.round_digits)
    else:
        print("Single-affordance combined file written. Run with --affordance all after all three tests for metrics.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
