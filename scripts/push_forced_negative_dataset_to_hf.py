#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


AFFORDANCES = ("sit", "run", "grasp")
SPLITS = ("train", "validation", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Push data/highlighted_images_v5_fixed_forced_negative to a Hugging Face dataset repo."
    )
    parser.add_argument("repo_id", help="HF dataset repo id, e.g. username/highlighted_images_v5_fixed_forced_negative")
    parser.add_argument(
        "--source-dir",
        default="data/highlighted_images_v5_fixed_forced_negative",
        help="Local dataset folder to upload.",
    )
    parser.add_argument("--private", action="store_true", help="Create the HF dataset repo as private.")
    parser.add_argument(
        "--commit-message",
        default="Upload highlighted_images_v5_fixed forced-negative dataset",
        help="Commit message for the upload.",
    )
    parser.add_argument(
        "--write-card",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write README.md dataset card into source-dir before uploading.",
    )
    return parser.parse_args()


def rel_glob(source_dir: Path, pattern: str) -> list[str]:
    return sorted(str(path.relative_to(source_dir)) for path in source_dir.glob(pattern))


def build_dataset_card(source_dir: Path) -> str:
    summary_path = source_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    lines = [
        "---",
        "dataset_info:",
        "  features:",
        "  - name: images",
        "    list: image",
        "  - name: messages",
        "    list:",
        "    - name: role",
        "      dtype: string",
        "    - name: content",
        "      dtype: string",
        "configs:",
    ]

    for affordance in AFFORDANCES:
        lines.append(f"- config_name: {affordance}")
        lines.append("  data_files:")
        for split in SPLITS:
            files = rel_glob(source_dir, f"{affordance}/data/{split}-*.parquet")
            if not files:
                continue

            lines.append(f"  - split: {split}")
            lines.append(f"    path: {affordance}/data/{split}-*.parquet")

    lines.extend(
        [
            "---",
            "",
            "# highlighted_images_v5_fixed_forced_negative",
            "",
            "Per-affordance filtered splits for the Qwen3-VL forced-negative experiments.",
            "",
            "Rows whose highlighted object is in the affordance-specific high-confidence negative class list are removed",
            "from the model train/validation/test splits. At final evaluation time those test rows should be forced to",
            '`{"<affordance>": "Firmly Negative"}` before computing metrics.',
            "",
            "## Configs",
            "",
            "Use one config per affordance:",
            "",
            "```python",
            "from datasets import load_dataset",
            "",
            'ds = load_dataset("REPO_ID", "sit")',
            'ds = load_dataset("REPO_ID", "run")',
            'ds = load_dataset("REPO_ID", "grasp")',
            "```",
            "",
            "## Row Counts",
            "",
            "| affordance | split | source rows | kept rows | forced-negative rows |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )

    for affordance in AFFORDANCES:
        for split in SPLITS:
            stats = summary[affordance][split]
            lines.append(
                f"| {affordance} | {split} | {stats['source_rows']} | "
                f"{stats['kept_rows']} | {stats['forced_negative_rows']} |"
            )

    lines.extend(
        [
            "",
            "The full generation summary is in `summary.json`.",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit(
            "Could not import huggingface_hub. Run this with the training env Python, e.g.\n"
            "  $SCRATCH/env/assets/bin/python scripts/push_forced_negative_dataset_to_hf.py <repo_id>\n"
            f"Original error: {exc}"
        ) from exc

    source_dir = Path(args.source_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {source_dir}")

    summary_path = source_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")

    if args.write_card:
        readme_path = source_dir / "README.md"
        readme_path.write_text(build_dataset_card(source_dir), encoding="utf-8")
        print(f"Wrote dataset card: {readme_path}")

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(source_dir),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message=args.commit_message,
        ignore_patterns=[".cache/*", "__pycache__/*", "*.lock"],
    )

    print(f"Uploaded dataset to: https://huggingface.co/datasets/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
