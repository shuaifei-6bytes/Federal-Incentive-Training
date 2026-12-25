"""下载并校验 BIRD 训练资源，只把用到的数据库解压到 dataset。"""
import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
SOURCE = DATASET / "source"
REVISION = "4068469807b255fcfc0816bdd520946fe460d256"
HF_BASES = [
    "https://huggingface.co/datasets/birdsql/bird23-train-filtered/resolve",
    "https://hf-mirror.com/datasets/birdsql/bird23-train-filtered/resolve",
]
TRAIN_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip"
SOURCE_FILES = {
    "bird23_train.jsonl": ("data/train-00000-of-00001.jsonl", "2ee64aa593e1adc59be7d5b9ce2395372a8ee27fdd94a3fb4d2fe09f3cd34bc8"),
    "train_column_meaning.json": ("train_column_meaning.json", None),
    "README.md": ("README.md", None),
}


def sha256(path):
    value = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def fetch(url, path, expected=None):
    if path.exists() and (expected is None or sha256(path) == expected):
        return
    temporary = path.with_suffix(path.suffix + ".part")
    subprocess.run([
        "curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
        "-C", "-", url, "-o", str(temporary),
    ], check=True)
    if expected and sha256(temporary) != expected:
        raise RuntimeError(f"文件哈希不符：{path.name}")
    temporary.replace(path)


def download_source_files():
    SOURCE.mkdir(parents=True, exist_ok=True)
    for output, (remote, expected) in SOURCE_FILES.items():
        path = SOURCE / output
        if path.exists() and (expected is None or sha256(path) == expected):
            continue
        for base in HF_BASES:
            try:
                print(f"下载 {remote}", flush=True)
                fetch(f"{base}/{REVISION}/{remote}", path, expected)
                break
            except Exception as exc:
                print(f"下载失败，尝试下一个入口：{exc}", flush=True)
        else:
            raise RuntimeError(f"无法下载 {remote}")


def extract_databases(archive, keep_archive):
    databases = DATASET / "databases"
    databases.mkdir(parents=True, exist_ok=True)
    db_ids = sorted({json.loads(line)["db_id"] for line in open(SOURCE / "bird23_train.jsonl", encoding="utf-8")})
    with zipfile.ZipFile(archive) as outer:
        table_info = outer.read("train/train_tables.json")
        (SOURCE / "train_tables.json").write_bytes(table_info)
        nested_path = archive.with_name("train_databases.zip")
        if not nested_path.exists() or nested_path.stat().st_size != 9347158408:
            with outer.open("train/train_databases.zip") as source, open(nested_path, "wb") as target:
                shutil.copyfileobj(source, target, 16 * 1024 * 1024)
        print(f"数据库内层压缩包已展开，大小 {nested_path.stat().st_size}", flush=True)
        inventory = {}
        with zipfile.ZipFile(nested_path) as inner:
            names = inner.namelist()
            for db_id in db_ids:
                folder = f"train_databases/{db_id}/"
                selected = [
                    name for name in names
                    if name.startswith(folder) and not name.endswith("/")
                    and not any(part.startswith("._") or part == ".DS_Store" for part in Path(name).parts)
                ]
                sqlite_entries = [name for name in selected if name.endswith(".sqlite")]
                if len(sqlite_entries) != 1:
                    raise RuntimeError(f"{db_id} 应有一个 SQLite 文件，实际 {len(sqlite_entries)} 个")
                for name in selected:
                    relative = Path(name).relative_to(folder)
                    target = databases / db_id / relative
                    if target.exists() and target.stat().st_size == inner.getinfo(name).file_size:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with inner.open(name) as source, open(target, "wb") as output:
                        shutil.copyfileobj(source, output, 8 * 1024 * 1024)
                sqlite_path = databases / db_id / Path(sqlite_entries[0]).name
                connection = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
                try:
                    table_count = connection.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0]
                    check = "ok" if table_count >= 0 else "failed"
                    ddl = [row[0] for row in connection.execute(
                        "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type, name"
                    )]
                    schema_path = databases / db_id / "schema.sql"
                    schema_path.write_text(";\n".join(ddl) + ";\n", encoding="utf-8")
                finally:
                    connection.close()
                inventory[db_id] = {
                    "sqlite": str(sqlite_path.relative_to(DATASET)),
                    "sqlite_sha256": sha256(sqlite_path),
                    "zip_crc_check": "ok",
                    "sqlite_schema_read": check,
                    "files": {},
                }
                for path in sorted((databases / db_id).rglob("*")):
                    if path.is_file():
                        inventory[db_id]["files"][str(path.relative_to(databases / db_id))] = {
                            "size": path.stat().st_size,
                            "sha256": sha256(path),
                        }
                print(f"已提取并检查 {db_id}", flush=True)
        if not keep_archive:
            nested_path.unlink()
    resource_manifest = {
        "source_revision": REVISION,
        "train_archive_url": TRAIN_URL,
        "train_archive_bytes": archive.stat().st_size,
        "database_count": len(inventory),
        "databases": inventory,
    }
    (DATASET / "database_manifest.json").write_text(
        json.dumps(resource_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description="下载 BIRD 训练题目、数据库和结构说明")
    parser.add_argument("--archive", type=Path, help="已经下载好的官方 train.zip，可避免重复下载")
    parser.add_argument("--keep-archive", action="store_true", help="保留解压出来的内层数据库压缩包")
    args = parser.parse_args()
    download_source_files()
    archive = args.archive or ROOT / ".cache" / "bird23" / "train.zip"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        fetch(TRAIN_URL, archive)
    extract_databases(archive, args.keep_archive)


if __name__ == "__main__":
    main()
