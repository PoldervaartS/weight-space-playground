import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


class ToolTrace:
    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id

    @classmethod
    def create(cls, path: Path | None = None) -> "ToolTrace":
        run_id = uuid4().hex
        if path is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            path = Path("artifacts/tool-traces") / f"{timestamp}_{run_id}.jsonl"

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8"):
            pass
        return cls(path, run_id)

    def record(self, event: str, **fields: Any) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "event": event,
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record, allow_nan=False) + "\n")
