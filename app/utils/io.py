import json
from pathlib import Path
from typing import Any

from app.domain.models import EvalCase


def load_json_file(path: str | Path) -> Any:
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


# FEATURE: Offline evaluation
def load_eval_cases(path: str | Path) -> list[EvalCase]:
    raw_payload = load_json_file(path)
    if not isinstance(raw_payload, list):
        raise ValueError("Evaluation dataset must be a list of cases")

    return [EvalCase.model_validate(item) for item in raw_payload]
