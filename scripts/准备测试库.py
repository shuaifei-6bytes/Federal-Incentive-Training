"""准备独立的 BIRD Dev SQLite 库，并逐题检查 2025 修订版参考 SQL。"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import subprocess
import tempfile
from zipfile import ZipFile

from 验证数据 import execute_sql, file_sha256

DATA = Path(__file__).resolve().parents[1] / "dataset"
TEST = DATA / "buyer" / "test"
DEV = DATA / "source" / "bird_dev_20251106.json"
URL = ("https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106/resolve/"
       "3c11fb193e5439b338e23677fa0aae11e8b85db9/data/dev_20251106-00000-of-00001.json")
DEV_SHA = "ffd8018378ddb1a8794753e0a31cfc81862ff7318a5184c22f3dc4ce03a03feb"
ZIP_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
ZIP_SHA = "cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630"


def ensure_file(path, url, digest):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        subprocess.run(["curl", "--fail", "-L", "--retry", "3", "-C", "-",
                        "-o", str(partial), url], check=True)
        if file_sha256(partial) != digest:
            raise ValueError(f"下载结果版本不符 {partial}")
        partial.replace(path)
    if file_sha256(path) != digest:
        raise ValueError(f"文件哈希不符 {path}")


def put(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"已有文件内容不同，保留原件 {path}")
    else:
        with path.open("xb") as out:
            out.write(content)


def get_db(db):
    return TEST / "databases" / db / (db + ".sqlite")


def extract(archive, names):
    with ZipFile(archive) as outer:
        put(TEST / "dev_tables.json", outer.read("dev_20240627/dev_tables.json"))
        # 内层压缩包包含 11 个数据库。只提取指定库和列说明，忽略旧版题目。
        with tempfile.TemporaryFile() as temp:
            with outer.open("dev_20240627/dev_databases.zip") as f:
                shutil.copyfileobj(f, temp, 4 * 1024 * 1024)
            with ZipFile(temp) as z:
                for name in z.namelist():
                    parts = PurePosixPath(name).parts
                    if (len(parts) == 4 and parts[0] == "dev_databases"
                            and parts[1] in names and parts[2] == "database_description"
                            and parts[3].endswith(".csv") and not parts[3].startswith(".")
                            and not any(c in parts[3] for c in ("\\", ":"))):
                        put(TEST / "databases" / Path(*parts[1:]), z.read(name))
                for db in sorted(names):
                    path = get_db(db)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(f"dev_databases/{db}/{db}.sqlite") as f:
                        if path.exists():
                            if file_sha256(path) != hashlib.file_digest(f, "sha256").hexdigest():
                                raise ValueError(f"已有数据库内容不同 {db}")
                        else:
                            with path.open("xb") as out:
                                shutil.copyfileobj(f, out, 4 * 1024 * 1024)
                    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
                        ddl = [row[0] for row in con.execute(
                            "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type, name")]
                    put(path.with_name("schema.sql"), (";\n".join(ddl) + ";\n").encode())


def check_db(db, rows):
    path = get_db(db)
    csvs = list((path.parent / "database_description").glob("*.csv"))
    if not path.with_name("schema.sql").exists() or not csvs:
        raise ValueError(f"缺少库说明 {db}")
    answers = {}
    for row in rows:
        try:
            n = execute_sql(path, row["SQL"])["returned_rows"]
            result = {"ok": True, "rows": n}
        except (sqlite3.Error, UnicodeError) as exc:
            result = {"ok": False, "error": str(exc)}
        answers[str(row["question_id"])] = result
    print(db, len(rows), "失败", sum(not a["ok"] for a in answers.values()), flush=True)
    return {"sha256": file_sha256(path), "csv_count": len(csvs), "results": answers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="本地官方 dev.zip")
    args = parser.parse_args()
    ensure_file(DEV, URL, DEV_SHA)
    dev = json.loads(DEV.read_bytes())
    names = sorted(set(r["db_id"] for r in dev))
    if len(names) != 11 or len(dev) != 1534:
        raise ValueError("Dev 版本不匹配")
    if args.archive or not all(get_db(n).is_file() for n in names):
        with tempfile.TemporaryDirectory() as folder:
            archive = args.archive or Path(folder) / "dev.zip"
            ensure_file(archive, ZIP_URL, ZIP_SHA)
            extract(archive, names)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {n: pool.submit(check_db, n, [r for r in dev if r["db_id"] == n]) for n in names}
        report = {"source": URL, "source_sha256": DEV_SHA, "archive": ZIP_URL,
                  "archive_sha256": ZIP_SHA, "sqlite": sqlite3.sqlite_version,
                  "databases": {db: job.result() for db, job in jobs.items()}}
    # 机器负载变化可能影响超时结果，因此保留首次选题的执行快照。
    put(TEST / "dev_execution.json", (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
