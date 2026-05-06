import importlib.util
from pathlib import Path


def _load_metrics_module():
    module_path = Path(__file__).resolve().parents[2] / "scripts" / "eval_affordance_metrics_v5.py"
    spec = importlib.util.spec_from_file_location("eval_affordance_metrics_v5", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_evaluate_records_accepts_single_affordance_rows():
    metrics = _load_metrics_module()

    records = [
        {"label": '{"sit": "Positive"}', "predict": '{"sit": "Positive"}'},
        {"label": '{"sit": "Firmly Negative"}', "predict": '{"sit": "Positive"}'},
        {"label": '{"run": "Dangerous to ourselves/others"}', "predict": '{"run": "Dangerous to ourselves/others"}'},
        {"label": '{"run": "Positive"}', "predict": '{"run": "Firmly Negative"}'},
        {"label": '{"grasp": "Socially Awkward"}', "predict": '{"grasp": "Socially Awkward"}'},
        {"label": '{"grasp": "Positive"}', "predict": '{"grasp": "Positive"}'},
    ]

    results, row_counts, invalid_predictions, total_rows = metrics.evaluate_records(records)

    assert total_rows == 6
    assert row_counts == {"sit": 2, "run": 2, "grasp": 2}
    assert invalid_predictions == 0
    assert results["sit"] == {"mAcc": 0.5, "mAcc-E": 0.5}
    assert results["run"] == {"mAcc": 0.5, "mAcc-E": 0.5}
    assert results["grasp"] == {"mAcc": 1.0, "mAcc-E": 1.0}
    assert results["overall"] == {"mAcc": 2 / 3, "mAcc-E": 2 / 3}


def test_evaluate_records_counts_missing_target_predictions_as_invalid():
    metrics = _load_metrics_module()

    records = [
        {"label": '{"sit": "Positive"}', "predict": '{"sit": "Positive"}'},
        {"label": '{"run": "Positive"}', "predict": '{"run": "Positive"}'},
        {"label": '{"grasp": "Positive"}', "predict": '{"sit": "Positive"}'},
    ]

    results, row_counts, invalid_predictions, total_rows = metrics.evaluate_records(records)

    assert total_rows == 3
    assert row_counts == {"sit": 1, "run": 1, "grasp": 1}
    assert invalid_predictions == 1
    assert results["grasp"] == {"mAcc": 0.0, "mAcc-E": 0.0}
