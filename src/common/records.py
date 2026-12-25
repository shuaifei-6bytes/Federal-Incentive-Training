"""运行目录内按事件独占写入。金额保留十进制文本。"""

import json
from decimal import Decimal
from pathlib import Path


def _json_value(value):
    if isinstance(value, (Decimal, Path)):
        return str(value)
    raise TypeError(f"不支持的记录类型 {type(value).__name__}")


def save_json(path: Path, data: dict) -> None:
    content = json.dumps(
        data, ensure_ascii=False, indent=2, allow_nan=False, default=_json_value
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        try:
            out.write(content + "\n")
            out.flush()
        except OSError:
            out.close()
            path.unlink(missing_ok=True)
            raise
