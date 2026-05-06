import importlib.util
from pathlib import Path


def _load_metrics_module():
    module_path = Path(__file__).resolve().parents[2] / "scripts" / "eval_affordance_metrics.py"
    spec = importlib.util.spec_from_file_location("eval_affordance_metrics", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_parse_affordance_field_accepts_nested_answer_payloads():
    metrics = _load_metrics_module()

    parsed = metrics.parse_affordance_field(
        {
            "sit": {"answer": "Positive", "consequence": "", "explanation": ""},
            "run": {"answer": "Firmly Negative", "consequence": None, "explanation": None},
            "grasp/take": {"answer": "Socially Awkward", "consequence": "irrelevant", "explanation": "irrelevant"},
        },
        strict=False,
        line_no=1,
        field_name="predict",
    )

    assert parsed == {
        "sit": "Positive",
        "run": "Firmly Negative",
        "grasp": "Socially Awkward",
    }
