"""使用独立只读连接比较 SQL 结果。忽略行顺序，保留行的重复次数及列顺序。"""

import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import monotonic

from .runner import GradeResult


def _authorize(action, arg1, arg2, database, source):
    allowed = (
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    )
    if action not in allowed or (arg2 or "").lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


class SQLiteGrader:
    def __init__(self, timeout_seconds: float = 30, max_rows: int = 100000):
        self.timeout_seconds = timeout_seconds
        self.max_rows = max_rows

    def _execute(self, path: Path, sql: str):
        uri = path.as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            db.set_authorizer(_authorize)
            deadline = monotonic() + self.timeout_seconds
            db.set_progress_handler(lambda: int(monotonic() > deadline), 1000)
            rows = Counter()
            cursor = db.execute(sql)
            if cursor.description is None:
                raise ValueError("SQL 未返回结果集")
            for number, row in enumerate(cursor, 1):
                if number > self.max_rows:
                    raise ValueError("SQL 结果超出行数上限")
                rows[row] += 1
            return len(cursor.description), rows

    def compare_results(self, predicted, reference) -> GradeResult:
        return GradeResult(predicted == reference)

    def grade(
        self, question: dict, model_answer: str, database_root: Path
    ) -> GradeResult:
        db_id = question["db_id"]
        root = Path(database_root).resolve()
        path = (root / db_id / f"{db_id}.sqlite").resolve()
        if not path.is_relative_to(root) or not path.is_file():
            return GradeResult(False, f"找不到数据库 {db_id}")
        phase = "模型 SQL"
        try:
            predicted = self._execute(path, model_answer)
            phase = "参考 SQL"
            reference = self._execute(path, question["SQL"])
            return self.compare_results(predicted, reference)
        except (sqlite3.Error, ValueError, OverflowError) as exc:
            return GradeResult(False, f"{phase} 执行失败，{exc}")
