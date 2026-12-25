"""核验题目划分、数据库资源和标准 SQL，并输出可审计报告。"""
import collections
import concurrent.futures
import hashlib
import json
import math
import sqlite3
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def file_sha256(path):
    value = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def distribution_stats(rows):
    lengths = [len(row["SQL"]) for row in rows]
    question_lengths = [len(row["question"]) for row in rows]
    return {
        "count": len(rows),
        "database_coverage": len({row["db_id"] for row in rows}),
        "database_counts": dict(sorted(collections.Counter(row["db_id"] for row in rows).items())),
        "sql_chars_mean": round(sum(lengths) / len(lengths), 3),
        "sql_chars_median": sorted(lengths)[len(lengths) // 2],
        "sql_chars_p90": sorted(lengths)[math.ceil(len(lengths) * 0.9) - 1],
        "question_chars_mean": round(sum(question_lengths) / len(question_lengths), 3),
    }


def execute_sql(database_path, sql):
    connection = sqlite3.connect(f"file:{database_path}?mode=ro&immutable=1", uri=True)
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}

    def authorize(action, arg1, arg2, database, source):
        return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY

    try:
        connection.execute("PRAGMA query_only = ON")
        connection.set_authorizer(authorize)
        start = time.monotonic()
        deadline = start + 30
        connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        cursor = connection.execute(sql)
        count = 0
        while True:
            batch = cursor.fetchmany(1000)
            if not batch:
                break
            count += len(batch)
        return {"ok": True, "returned_rows": count, "elapsed_seconds": round(time.monotonic() - start, 4)}
    finally:
        connection.close()


def validate_group(task):
    db_id, database_path, rows = task
    anomalies = []
    for row in rows:
        try:
            execute_sql(database_path, row["SQL"])
        except Exception as exc:
            anomalies.append({
                "question_id": row["question_id"],
                "db_id": db_id,
                "split": row["split"],
                "question": row["question"],
                "SQL": row["SQL"],
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    return db_id, len(rows), anomalies


def main():
    import argparse

    parser = argparse.ArgumentParser(description="核验题目划分、数据库资源和标准 SQL")
    parser.add_argument("--sqlite-root", type=Path, default=DATASET, help="数据库目录的父目录，默认是 dataset")
    parser.add_argument("--workers", type=int, default=4, help="并行验证进程数")
    parser.add_argument("--rehash-databases", action="store_true", help="重新计算大型 SQLite 文件哈希，默认只核对下载时记录的哈希")
    args = parser.parse_args()
    sqlite_root = args.sqlite_root.resolve()
    manifest = json.load(open(DATASET / "bird23_split_manifest.json", encoding="utf-8"))
    source_path = DATASET / "source" / "bird23_train.jsonl"
    source = read_jsonl(source_path)
    if len(source) != 6601 or file_sha256(source_path) != manifest["source_sha256"]:
        raise RuntimeError("官方题目文件行数或哈希不符")
    source = [{"question_id": index, **row} for index, row in enumerate(source, 1)]
    source_by_id = {row["question_id"]: row for row in source}
    errors = []
    clients = []
    client_reports = []
    for index, entry in enumerate(manifest["clients"], 1):
        path = DATASET / entry["path"]
        rows = read_jsonl(path)
        clients.extend(rows)
        if len(rows) != 500:
            errors.append(f"client_{index:02d} 题量为 {len(rows)}")
        if file_sha256(path) != entry["sha256"]:
            errors.append(f"client_{index:02d} 文件哈希变化")
        if any(row != source_by_id.get(row["question_id"]) for row in rows):
            errors.append(f"client_{index:02d} 含与官方原文不符的题目")
        stats = distribution_stats(rows)
        stats["client_id"] = f"client_{index:02d}"
        client_reports.append(stats)
    reserve_path = DATASET / manifest["unassigned"]["path"]
    reserve = read_jsonl(reserve_path)
    if len(reserve) != 1601:
        errors.append(f"备用集题量为 {len(reserve)}")
    if file_sha256(reserve_path) != manifest["unassigned"]["sha256"]:
        errors.append("备用集文件哈希变化")
    if any(row != source_by_id.get(row["question_id"]) for row in reserve):
        errors.append("备用集含与官方原文不符的题目")
    all_rows = clients + reserve
    ids = [row["question_id"] for row in all_rows]
    if len(ids) != 6601 or len(set(ids)) != 6601 or set(ids) != set(source_by_id):
        errors.append("全体题目 ID 不完整或重复")
    training_ids = {row["question_id"] for row in clients}
    if len(training_ids) != 5000:
        errors.append("训练集题量不是 5000")
    duplicate_groups = []
    for fields in [("question",), ("db_id", "SQL")]:
        groups = collections.defaultdict(list)
        for row in all_rows:
            key = tuple(" ".join(unicodedata.normalize("NFKC", row[field]).casefold().split()) for field in fields)
            groups[key].append(row["question_id"])
        for key, members in groups.items():
            if len(members) > 1:
                duplicate_groups.append({"kind": fields[-1], "question_ids": members})
                if set(members) & training_ids:
                    errors.append(f"训练集存在重复候选 {members}")
    database_manifest_path = DATASET / "database_manifest.json"
    database_manifest = json.load(open(database_manifest_path, encoding="utf-8")) if database_manifest_path.exists() else {"databases": {}}
    db_manifest = database_manifest.get("databases", {})
    required_dbs = {row["db_id"] for row in all_rows}
    if required_dbs - set(db_manifest):
        errors.append(f"数据库清单缺少 {sorted(required_dbs - set(db_manifest))}")
    integrity = {}
    database_paths = {}
    for db_id in sorted(required_dbs):
        entry = db_manifest.get(db_id)
        if not entry:
            continue
        relative_sqlite = Path(entry["sqlite"]).relative_to("databases")
        path = sqlite_root / relative_sqlite
        database_paths[db_id] = path
        if not path.is_file():
            errors.append(f"{db_id} 缺少 SQLite 文件")
            continue
        if args.rehash_databases and file_sha256(path) != entry["sqlite_sha256"]:
            errors.append(f"{db_id} SQLite 哈希变化")
        connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
        try:
            table_count = connection.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0]
            integrity[db_id] = "ok" if table_count >= 0 else "failed"
            if integrity[db_id] != "ok":
                errors.append(f"{db_id} 结构读取失败")
        finally:
            connection.close()
        if not (sqlite_root / db_id / "schema.sql").is_file():
            errors.append(f"{db_id} 缺少 schema.sql")
        if not list((sqlite_root / db_id / "database_description").glob("*.csv")):
            errors.append(f"{db_id} 缺少数据库说明 CSV")
    grouped_rows = collections.defaultdict(list)
    for row in all_rows:
        grouped_rows[row["db_id"]].append({
            **row,
            "split": "train" if row["question_id"] in training_ids else "reserve",
        })
    tasks = [(db_id, str(database_paths[db_id]), rows) for db_id, rows in grouped_rows.items() if db_id in database_paths]
    anomalies = []
    completed = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [executor.submit(validate_group, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            db_id, checked, group_anomalies = future.result()
            anomalies.extend(group_anomalies)
            completed += checked
            print(f"已完成 {db_id}，累计 {completed}/6601 条 SQL", flush=True)
    anomalies.sort(key=lambda row: row["question_id"])
    training_db_counts = collections.Counter(row["db_id"] for row in clients)
    for stats in client_reports:
        distance = 0.5 * sum(abs(stats["database_counts"].get(db, 0) / 500 - count / 5000) for db, count in training_db_counts.items())
        stats["database_distribution_tv_distance"] = round(distance, 6)
    report = {
        "ok": not errors and not anomalies,
        "source_rows": len(source),
        "training_rows": len(clients),
        "reserve_rows": len(reserve),
        "unique_question_ids": len(set(ids)),
        "client_count": len(client_reports),
        "database_count": len(required_dbs),
        "duplicate_candidate_rows": len(manifest["set_aside_duplicate_candidate_rows"]),
        "duplicate_groups_in_all_data": duplicate_groups,
        "clients": client_reports,
        "reserve": distribution_stats(reserve),
        "sqlite_schema_read": integrity,
        "sql_execution": {
            "checked": len(all_rows),
            "succeeded": len(all_rows) - len(anomalies),
            "failed": len(anomalies),
            "workers": max(1, args.workers),
            "sqlite_root": str(sqlite_root),
            "database_hash_recheck": args.rehash_databases,
            "environment": "SQLite mode=ro immutable=1 query_only=ON read-only authorizer per-query 30s timeout",
        },
        "errors": errors,
    }
    (DATASET / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(DATASET / "sql_execution_anomalies.jsonl", "w", encoding="utf-8") as handle:
        for anomaly in anomalies:
            handle.write(json.dumps(anomaly, ensure_ascii=False) + "\n")
    print(json.dumps({
        "ok": report["ok"],
        "clients": [stats["count"] for stats in client_reports],
        "database_coverage": [stats["database_coverage"] for stats in client_reports],
        "reserve": len(reserve),
        "sql_succeeded": report["sql_execution"]["succeeded"],
        "sql_failed": len(anomalies),
        "errors": errors,
        "report": str(DATASET / "validation_report.json"),
    }, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
