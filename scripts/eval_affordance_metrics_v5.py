#!/usr/bin/env python3

import argparse
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


AFFORDANCES = ("sit", "run", "grasp")
AFFORDANCE_KEY_ALIASES = {
    "grasp/take": "grasp",
    "grasp or take": "grasp",
    "take": "grasp",
}

FINE_ID_TO_LABEL = {
    0: "Firmly Negative",
    1: "Dangerous to ourselves/others",
    2: "Object Non-functional",
    3: "Physical Obstacle",
    4: "Socially Awkward",
    5: "Socially Forbidden",
    6: "Positive",
}

LABEL_ALIASES = {
    "0": FINE_ID_TO_LABEL[0],
    "1": FINE_ID_TO_LABEL[1],
    "2": FINE_ID_TO_LABEL[2],
    "3": FINE_ID_TO_LABEL[3],
    "4": FINE_ID_TO_LABEL[4],
    "5": FINE_ID_TO_LABEL[5],
    "6": FINE_ID_TO_LABEL[6],
    "firmly negative": FINE_ID_TO_LABEL[0],
    "negative": FINE_ID_TO_LABEL[0],
    "dangerous to ourselves/others": FINE_ID_TO_LABEL[1],
    "dangerous to ourselves or others": FINE_ID_TO_LABEL[1],
    "object non-functional": FINE_ID_TO_LABEL[2],
    "object non functional": FINE_ID_TO_LABEL[2],
    "object nonfunctional": FINE_ID_TO_LABEL[2],
    "physical obstacle": FINE_ID_TO_LABEL[3],
    "socially awkward": FINE_ID_TO_LABEL[4],
    "socially forbidden": FINE_ID_TO_LABEL[5],
    "positive": FINE_ID_TO_LABEL[6],
}

COARSE_LABEL_TO_ID = {
    FINE_ID_TO_LABEL[0]: 0,
    FINE_ID_TO_LABEL[6]: 1,
    FINE_ID_TO_LABEL[1]: 2,
    FINE_ID_TO_LABEL[2]: 2,
    FINE_ID_TO_LABEL[3]: 2,
    FINE_ID_TO_LABEL[4]: 2,
    FINE_ID_TO_LABEL[5]: 2,
}


def normalize_text(value: str) -> str:
    return " ".join(value.strip().replace("_", " ").split()).lower()


def canonicalize_affordance_key(value: Any) -> str:
    normalized = normalize_text(str(value))
    return AFFORDANCE_KEY_ALIASES.get(normalized, normalized)


def canonicalize_label(value: Any) -> str | None:
    if value is None:
        return None

    if isinstance(value, dict):
        for key in ("answer", "label", "value"):
            if key in value:
                canonical = canonicalize_label(value[key])
                if canonical is not None:
                    return canonical
        return None

    if isinstance(value, list):
        for item in value:
            canonical = canonicalize_label(item)
            if canonical is not None:
                return canonical
        return None

    if isinstance(value, bool):
        return None

    if isinstance(value, int):
        return FINE_ID_TO_LABEL.get(value)

    if isinstance(value, float):
        if value.is_integer():
            return FINE_ID_TO_LABEL.get(int(value))
        return None

    if not isinstance(value, str):
        return None

    normalized = normalize_text(value.strip("`'\""))
    return LABEL_ALIASES.get(normalized)


def normalize_mapping(raw: dict[str, Any], *, strict: bool, line_no: int, field_name: str) -> dict[str, str]:
    normalized: dict[str, str] = {}

    for key, value in raw.items():
        key_name = canonicalize_affordance_key(key)
        if key_name not in AFFORDANCES:
            continue

        canonical = canonicalize_label(value)
        if canonical is None:
            if strict:
                raise ValueError(
                    f"Line {line_no}: unsupported {field_name}.{key_name} label value: {value!r}"
                )
            continue

        normalized[key_name] = canonical

    return normalized


def try_load_object(text: str) -> dict[str, Any] | None:
    loaders = (json.loads, ast.literal_eval)
    for loader in loaders:
        try:
            candidate = loader(text)
        except Exception:
            continue
        if isinstance(candidate, dict):
            return candidate
    return None


def extract_object_text(text: str) -> str | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return text[start : end + 1]


def parse_affordance_field(value: Any, *, strict: bool, line_no: int, field_name: str) -> dict[str, str]:
    if isinstance(value, dict):
        return normalize_mapping(value, strict=strict, line_no=line_no, field_name=field_name)

    if value is None:
        return {}

    if not isinstance(value, str):
        if strict:
            raise ValueError(f"Line {line_no}: {field_name} must be a JSON object or string, got {type(value).__name__}")
        return {}

    stripped = value.strip()
    candidates = [stripped]

    if stripped.startswith("```") and stripped.endswith("```"):
        fence_lines = stripped.splitlines()
        if len(fence_lines) >= 3:
            candidates.append("\n".join(fence_lines[1:-1]).strip())

    object_text = extract_object_text(stripped)
    if object_text is not None:
        candidates.append(object_text)

    for candidate in candidates:
        parsed = try_load_object(candidate)
        if parsed is not None:
            return normalize_mapping(parsed, strict=strict, line_no=line_no, field_name=field_name)

    if strict:
        raise ValueError(f"Line {line_no}: could not parse {field_name} as a JSON-like object")

    return {}


def compute_mean_accuracy(buckets: dict[Any, list[float]]) -> float | None:
    if not buckets:
        return None

    per_class_scores = []
    for scores in buckets.values():
        if scores:
            per_class_scores.append(sum(scores) / len(scores))

    if not per_class_scores:
        return None

    return sum(per_class_scores) / len(per_class_scores)


def resolve_input_path(arg_path: str | None) -> Path:
    if arg_path:
        path = Path(arg_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Prediction file not found: {path}")
        return path

    repo_root = Path(__file__).resolve().parent.parent
    preferred = repo_root / "saves/qwen3-vl-32b-highlighted_images/lora/test_predict/generated_predictions.jsonl"
    if preferred.exists():
        return preferred

    matches = []
    for pattern in ("generated_predictions.jsonl", "generated_prediction.jsonl"):
        matches.extend(repo_root.glob(f"**/{pattern}"))

    unique_matches = sorted({path.resolve() for path in matches})
    if len(unique_matches) == 1:
        return unique_matches[0]

    if len(unique_matches) > 1:
        joined = "\n".join(str(path) for path in unique_matches)
        raise FileNotFoundError(
            "Found multiple prediction files. Pass the target path explicitly:\n"
            f"{joined}"
        )

    raise FileNotFoundError(
        "No prediction file found. Pass a path to `generated_predictions.jsonl` explicitly."
    )


def round_results(results: dict[str, dict[str, float]], round_digits: int) -> dict[str, dict[str, float]]:
    return {
        name: {metric_name: round(metric_value, round_digits) for metric_name, metric_value in metrics.items()}
        for name, metrics in results.items()
    }


def format_table(results: dict[str, dict[str, float]], input_path: Path, round_digits: int) -> str:
    columns = ("sit", "run", "grasp", "overall")
    group_width = 19
    sub_width = max(9, round_digits + 5)

    lines = [f"File: {input_path}"]
    lines.append(
        f"{'':8}"
        + "".join(f"{name.title():^{group_width}}" for name in columns)
    )
    lines.append(
        f"{'Score':8}"
        + "".join(
            f"{'mAcc':>{sub_width}} {'mAcc-E':>{sub_width}}"
            for _ in columns
        )
    )
    lines.append(
        f"{'':8}"
        + "".join(
            f"{results[name]['mAcc']:{sub_width}.{round_digits}f} "
            f"{results[name]['mAcc-E']:{sub_width}.{round_digits}f}"
            for name in columns
        )
    )
    return "\n".join(lines)


def resolve_row_affordances(gold: dict[str, str], *, line_no: int) -> tuple[str, ...]:
    if not gold:
        raise ValueError(f"Line {line_no}: missing gold affordance label")

    if len(gold) == 1:
        return tuple(gold.keys())

    if set(gold) == set(AFFORDANCES):
        return AFFORDANCES

    return tuple(gold.keys())


def evaluate_records(
    records: Iterable[dict[str, Any]],
) -> tuple[dict[str, dict[str, float]], dict[str, int], int, int]:
    metrics = {
        affordance: {
            "coarse": defaultdict(list),
            "fine": defaultdict(list),
        }
        for affordance in AFFORDANCES
    }
    row_counts = {affordance: 0 for affordance in AFFORDANCES}
    invalid_predictions = 0
    total_rows = 0

    for line_no, record in enumerate(records, start=1):
        total_rows += 1

        gold = parse_affordance_field(record.get("label"), strict=True, line_no=line_no, field_name="label")
        pred = parse_affordance_field(record.get("predict"), strict=False, line_no=line_no, field_name="predict")
        target_affordances = resolve_row_affordances(gold, line_no=line_no)

        row_invalid = False

        for affordance in target_affordances:
            gold_label = gold.get(affordance)
            if gold_label is None:
                raise ValueError(f"Line {line_no}: missing gold label for `{affordance}`")

            row_counts[affordance] += 1
            pred_label = pred.get(affordance)
            row_invalid = row_invalid or pred_label is None

            metrics[affordance]["fine"][gold_label].append(float(pred_label == gold_label))

            gold_coarse = COARSE_LABEL_TO_ID[gold_label]
            pred_coarse = COARSE_LABEL_TO_ID.get(pred_label) if pred_label is not None else None
            metrics[affordance]["coarse"][gold_coarse].append(float(pred_coarse == gold_coarse))

        if row_invalid:
            invalid_predictions += 1

    missing_affordances = [affordance for affordance in AFFORDANCES if row_counts[affordance] == 0]
    if missing_affordances:
        missing = ", ".join(missing_affordances)
        raise ValueError(f"No rows found for affordance(s): {missing}")

    results: dict[str, dict[str, float]] = {}
    for affordance in AFFORDANCES:
        coarse_acc = compute_mean_accuracy(metrics[affordance]["coarse"])
        fine_acc = compute_mean_accuracy(metrics[affordance]["fine"])

        if coarse_acc is None or fine_acc is None:
            raise ValueError(f"Could not compute metrics for `{affordance}`")

        results[affordance] = {"mAcc": coarse_acc, "mAcc-E": fine_acc}

    results["overall"] = {
        "mAcc": sum(results[aff]["mAcc"] for aff in AFFORDANCES) / len(AFFORDANCES),
        "mAcc-E": sum(results[aff]["mAcc-E"] for aff in AFFORDANCES) / len(AFFORDANCES),
    }

    return results, row_counts, invalid_predictions, total_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute affordance mAcc and mAcc-E from v5 generated predictions.")
    parser.add_argument("input_path", nargs="?", help="Path to generated_predictions.jsonl")
    parser.add_argument("round_digits", nargs="?", type=int, help="Number of decimals to keep in final output")
    parser.add_argument("output_path", nargs="?", help="Path to the output JSON file")
    parser.add_argument("-r", "--round", dest="round_digits_flag", type=int, help="Number of decimals to keep in final output")
    args = parser.parse_args()

    if args.input_path and args.round_digits is None:
        candidate = args.input_path.strip()
        if candidate.lstrip("+-").isdigit() and not Path(candidate).expanduser().exists():
            args.round_digits = int(candidate)
            args.input_path = None

    args.round_digits = args.round_digits_flag if args.round_digits_flag is not None else args.round_digits
    if args.round_digits is None:
        args.round_digits = 4

    if args.round_digits < 0:
        raise ValueError("round_digits must be >= 0")

    return args


def main() -> int:
    try:
        args = parse_args()
        input_path = resolve_input_path(args.input_path)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1

    records = []
    with input_path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))

    if not records:
        print(f"No rows found in {input_path}", file=sys.stderr)
        return 1

    try:
        results, row_counts, invalid_predictions, total_rows = evaluate_records(records)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    rounded_results = round_results(results, args.round_digits)
    output_path = Path(args.output_path).expanduser() if args.output_path else input_path.parent / "affordance_metrics_v5.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "input_file": str(input_path),
        "num_rows": total_rows,
        "num_rows_per_affordance": row_counts,
        "invalid_predictions": invalid_predictions,
        "round_digits": args.round_digits,
        "sit": rounded_results["sit"],
        "run": rounded_results["run"],
        "grasp": rounded_results["grasp"],
        "overall": rounded_results["overall"],
    }

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(format_table(rounded_results, input_path, args.round_digits))
    print(f"Saved metrics to: {output_path}")

    if invalid_predictions:
        print(
            f"Warning: treated {invalid_predictions} row(s) with missing or unparseable predictions as incorrect.",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
