"""Validate the runnable-kernel evidence references and their review window."""

import json
from datetime import date
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    record = json.loads((root / "docs/evidence.json").read_text("utf-8"))
    assert record["project"] == "cuda-examples"
    assert record["schema_version"] == 1
    assert date.fromisoformat(record["reviewed"]) <= date.today()
    assert date.today() <= date.fromisoformat(record["review_due"])
    for reference in record["references"]:
        path = (root / reference).resolve()
        assert not Path(reference).is_absolute()
        assert path.is_relative_to(root) and path.is_file()
    assert (
        record["approval"] == "conversation:2026-12-09-complete-portfolio-development"
    )
    print("governance: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
