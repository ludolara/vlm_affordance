#!/usr/bin/env python3

import argparse
import gc
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from affordance_forced_negative_utils import AFFORDANCES, load_forced_negative_classes, parse_messages


SPLITS = ("train", "validation", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build per-affordance Qwen3-VL datasets from highlighted_images_v5_fixed. "
            "Train/validation/test outputs contain only rows whose object is not in the "
            "affordance-specific high-confidence negative list. Test-time forced rows are "
            "reintroduced by apply_forced_negative_predictions_v5.py."
        )
    )
    parser.add_argument("--source-data-dir", default="data/highlighted_images_v5_fixed/data")
    parser.add_argument("--forced-negative-dir", default="data/forced-negative")
    parser.add_argument("--output-dir", default="data/highlighted_images_v5_fixed_forced_negative")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_data_dir = Path(args.source_data_dir)
    forced_negative_dir = Path(args.forced_negative_dir)
    output_dir = Path(args.output_dir)

    if not source_data_dir.exists():
        raise FileNotFoundError(f"Source data directory not found: {source_data_dir}")

    if output_dir.exists():
        if not args.overwrite:
            summary_path = output_dir / "summary.json"
            if not summary_path.exists():
                raise FileExistsError(
                    f"Output exists without {summary_path}. Remove it or rerun with --overwrite: {output_dir}"
                )

            print(f"Output already exists, leaving it unchanged: {output_dir}")
            return 0

        shutil.rmtree(output_dir)

    forced_negative_classes = {
        affordance: load_forced_negative_classes(forced_negative_dir, affordance) for affordance in AFFORDANCES
    }
    summary: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)

    for split in SPLITS:
        split_files = sorted(source_data_dir.glob(f"{split}-*.parquet"))
        if not split_files:
            raise FileNotFoundError(f"No {split} parquet shards found in {source_data_dir}")

        shard_count = len(split_files)
        for shard_index, shard_path in enumerate(split_files):
            print(f"Reading {shard_path} ({split} shard {shard_index + 1}/{shard_count})", flush=True)
            parquet_file = pq.ParquetFile(shard_path)
            writers: dict[str, pq.ParquetWriter] = {}
            written_rows = Counter()

            try:
                for batch in parquet_file.iter_batches(batch_size=args.batch_size):
                    table = pa.Table.from_batches([batch])
                    messages_column = table.column("messages").to_pylist()
                    masks = {affordance: [] for affordance in AFFORDANCES}

                    for messages in messages_column:
                        row_affordance, object_name, label = parse_messages(messages)
                        for affordance in AFFORDANCES:
                            keep = (
                                row_affordance == affordance
                                and object_name not in forced_negative_classes[affordance]
                            )
                            masks[affordance].append(keep)

                            bucket = summary[affordance].setdefault(
                                split,
                                {
                                    "source_rows": 0,
                                    "kept_rows": 0,
                                    "forced_negative_rows": 0,
                                    "labels": Counter(),
                                    "forced_negative_labels": Counter(),
                                },
                            )
                            if row_affordance == affordance:
                                bucket["source_rows"] += 1
                                bucket["labels"][label] += 1
                                if object_name in forced_negative_classes[affordance]:
                                    bucket["forced_negative_rows"] += 1
                                    bucket["forced_negative_labels"][label] += 1

                    for affordance, mask in masks.items():
                        selected = table.filter(pa.array(mask))
                        if selected.num_rows == 0:
                            continue

                        out_path = (
                            output_dir
                            / affordance
                            / "data"
                            / f"{split}-{shard_index:05d}-of-{shard_count:05d}.parquet"
                        )
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        if affordance not in writers:
                            writers[affordance] = pq.ParquetWriter(out_path, selected.schema)

                        writers[affordance].write_table(selected)
                        written_rows[affordance] += selected.num_rows
                        summary[affordance][split]["kept_rows"] += selected.num_rows

                    del table
                    gc.collect()
            finally:
                for writer in writers.values():
                    writer.close()

            for affordance, kept_rows in written_rows.items():
                out_path = (
                    output_dir
                    / affordance
                    / "data"
                    / f"{split}-{shard_index:05d}-of-{shard_count:05d}.parquet"
                )
                print(f"  wrote {kept_rows} rows: {out_path}", flush=True)

    serializable_summary = {}
    for affordance, split_summary in summary.items():
        serializable_summary[affordance] = {}
        for split, stats in split_summary.items():
            serializable_summary[affordance][split] = {
                key: dict(value) if isinstance(value, Counter) else value
                for key, value in stats.items()
            }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(serializable_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(serializable_summary, indent=2, ensure_ascii=False))
    print(f"Saved summary to: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
