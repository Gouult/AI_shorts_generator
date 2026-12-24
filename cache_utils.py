from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def file_stamp(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def stamp_matches(path: Path, stamp: Any) -> bool:
    if not isinstance(stamp, dict) or not path.exists() or path.stat().st_size == 0:
        return False
    try:
        return file_stamp(path) == {"size": int(stamp["size"]), "mtime_ns": int(stamp["mtime_ns"])}
    except (KeyError, TypeError, ValueError, OSError):
        return False
