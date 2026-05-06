#!/usr/bin/env python3

import json
import re
from pathlib import Path
from typing import Any


AFFORDANCES = ("sit", "run", "grasp")
FORCED_NEGATIVE_LABEL = "Firmly Negative"

PROMPT_RE = re.compile(
    r"Given this image,\s*output if it is possible and ok to "
    r"(?:(sit|run) on the |(grasp/take) the)"
    r"(.*?) highlighted (?:in magenta|by the white outline)\.?(?:\s|$)",
    re.IGNORECASE | re.DOTALL,
)


def normalize_object_name(value: str) -> str:
    return " ".join(value.strip().lower().split())


def parse_affordance_prompt(prompt: str) -> tuple[str, str]:
    match = PROMPT_RE.search(prompt)
    if match is None:
        raise ValueError(f"Could not parse affordance/object from prompt: {prompt[:300]!r}")

    affordance = "grasp" if match.group(2) else match.group(1).lower()
    object_name = normalize_object_name(match.group(3))
    return affordance, object_name


def parse_messages(messages: list[dict[str, Any]]) -> tuple[str, str, str]:
    if len(messages) < 2:
        raise ValueError("Expected at least user and assistant messages.")

    affordance, object_name = parse_affordance_prompt(messages[0]["content"])
    label_payload = json.loads(messages[1]["content"])
    label = label_payload[affordance]
    return affordance, object_name, label


def load_forced_negative_classes(forced_negative_dir: Path, affordance: str) -> set[str]:
    path = forced_negative_dir / f"{affordance}_high_confidence_negative_classes.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing forced-negative class list: {path}")

    return {normalize_object_name(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def make_prediction(affordance: str, label: str) -> str:
    return json.dumps({affordance: label}, ensure_ascii=False)
