"""按数据库分层，把 BIRD23 划分为十份互不重复的本地训练集。"""
import argparse
import collections
import hashlib
import json
import random
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
SOURCE = DATASET / "source" / "bird23_train.jsonl"
SEED = 42
CLIENTS = 10
CLIENT_SIZE = 500


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source():
    rows = []
    for number, line in enumerate(open(SOURCE, encoding="utf-8"), 1):
        row = json.loads(line)
        rows.append({"question_id": number, "db_id": row["db_id"], "question": row["question"], "evidence": row["evidence"], "SQL": row["SQL"]})
    return rows


def duplicate_ids(rows):
    duplicates = set()
    for fields in [("question",), ("db_id", "SQL")]:
        groups = collections.defaultdict(list)
        for row in rows:
            key = tuple(normalize(row[field]) for field in fields)
            groups[key].append(row["question_id"])
        for members in groups.values():
            if len(members) > 1:
                duplicates.update(members)
    return duplicates


def largest_remainder(counts, total):
    overall = sum(counts.values())
    exact = {db: count * total / overall for db, count in counts.items()}
    quota = {db: int(value) for db, value in exact.items()}
    for db in sorted(counts, key=lambda key: (-(exact[key] - quota[key]), key))[:total - sum(quota.values())]:
        quota[db] += 1
    return quota


def build_split(rows):
    rng = random.Random(SEED)
    counts = collections.Counter(row["db_id"] for row in rows)
    quota = largest_remainder(counts, CLIENTS * CLIENT_SIZE)
    duplicates = duplicate_ids(rows)
    clients = [[] for _ in range(CLIENTS)]
    selected_ids = set()
    for db_index, db_id in enumerate(sorted(counts)):
        pool = [row for row in rows if row["db_id"] == db_id and row["question_id"] not in duplicates]
        chosen = rng.sample(pool, quota[db_id])
        chosen.sort(key=lambda row: (len(row["SQL"]), row["question_id"]))
        full_group_size = quota[db_id] - quota[db_id] % CLIENTS
        for position, row in enumerate(chosen):
            if position % CLIENTS == 0:
                permutation = list(range(CLIENTS))
                rng.shuffle(permutation)
            if position >= full_group_size:
                minimum = min(len(client) for client in clients)
                candidates = [index for index, client in enumerate(clients) if len(client) == minimum]
                rng.shuffle(candidates)
                client_index = candidates[0]
            else:
                client_index = permutation[position % CLIENTS]
            clients[client_index].append(row)
            selected_ids.add(row["question_id"])
    if any(len(client) != CLIENT_SIZE for client in clients):
        raise RuntimeError("分层分配后客户端题量不相等")
    for client_index, client in enumerate(clients):
        random.Random(SEED + client_index + 1).shuffle(client)
    reserve = [row for row in rows if row["question_id"] not in selected_ids]
    return clients, reserve, duplicates, quota


def write_split(rows, output):
    clients, reserve, duplicates, quota = build_split(rows)
    output.mkdir(parents=True, exist_ok=False)
    client_entries = []
    for index, client in enumerate(clients, 1):
        path = output / "clients" / f"client_{index:02d}" / "train.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            for row in client:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        client_entries.append({
            "path": str(path.relative_to(output)),
            "count": len(client),
            "sha256": file_sha256(path),
            "database_counts": dict(sorted(collections.Counter(row["db_id"] for row in client).items())),
        })
    reserve_path = output / "reserve" / "bird23_remaining.jsonl"
    reserve_path.parent.mkdir(parents=True, exist_ok=True)
    with open(reserve_path, "w", encoding="utf-8") as handle:
        for row in reserve:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "source": f"https://huggingface.co/datasets/birdsql/bird23-train-filtered/resolve/4068469807b255fcfc0816bdd520946fe460d256/data/train-00000-of-00001.jsonl",
        "source_sha256": file_sha256(SOURCE),
        "source_rows": len(rows),
        "question_id": "1-based row number in the pinned source file. This field was added for tracking.",
        "seed": SEED,
        "sampling": "Repeated normalized question text anywhere, or repeated normalized SQL within a database, is set aside in full. Database quotas use the largest remainder method on source counts. Within each database, eligible rows are sampled with seed 42, sorted by SQL character length, distributed in shuffled groups of ten. Incomplete groups go to the currently smallest clients with randomized tie-breaking. Each client file is then shuffled with seed 42 plus client number.",
        "set_aside_duplicate_candidate_rows": sorted(duplicates),
        "training_counts_by_db": quota,
        "clients": client_entries,
        "unassigned": {
            "path": str(reserve_path.relative_to(output)),
            "count": len(reserve),
            "sha256": file_sha256(reserve_path),
            "database_counts": dict(sorted(collections.Counter(row["db_id"] for row in reserve).items())),
        },
        "training_rules": {
            "client_local_pool_size": CLIENT_SIZE,
            "allowed_questions_per_round": [5, 10, 15, 20, 25, 30],
            "rounds_per_won_segment": 5,
            "segment_rule": "每段中标后连续训练五轮，段内每轮题量保持不变",
            "sampling_rule": "只划分本地训练池，不提前划分轮次，训练程序按 question_id 动态取题",
        },
    }
    (output / "bird23_split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "clients": [len(x) for x in clients], "reserve": len(reserve), "duplicate_candidates": len(duplicates)}, ensure_ascii=False))


def check_existing(rows):
    manifest = json.load(open(DATASET / "bird23_split_manifest.json", encoding="utf-8"))
    clients = []
    errors = []
    for entry in manifest["clients"]:
        path = DATASET / entry["path"]
        client = [json.loads(line) for line in open(path, encoding="utf-8")]
        clients.extend(client)
        if len(client) != CLIENT_SIZE or file_sha256(path) != entry["sha256"]:
            errors.append(f"{path} 题量或哈希不符")
    reserve_path = DATASET / manifest["unassigned"]["path"]
    reserve = [json.loads(line) for line in open(reserve_path, encoding="utf-8")]
    all_rows = clients + reserve
    ids = [row["question_id"] for row in all_rows]
    source_by_id = {row["question_id"]: row for row in rows}
    if len(ids) != len(set(ids)) or set(ids) != set(source_by_id):
        errors.append("题目 ID 不完整或重复")
    for row in all_rows:
        if row != source_by_id.get(row["question_id"]):
            errors.append(f"题目 {row['question_id']} 与官方原文不符")
            break
    training_ids = {row["question_id"] for row in clients}
    if training_ids & duplicate_ids(rows):
        errors.append("训练集中仍含重复候选题目")
    print(json.dumps({"ok": not errors, "clients": CLIENTS * [CLIENT_SIZE], "reserve": len(reserve), "unique_ids": len(set(ids)), "errors": errors}, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="检查现有划分，或生成一份新的可复现划分")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="核验现有划分，不覆盖文件")
    mode.add_argument("--output", type=Path, help="生成新划分到空目录，不覆盖现有数据")
    args = parser.parse_args()
    rows = load_source()
    if args.check:
        check_existing(rows)
    else:
        write_split(rows, args.output)


if __name__ == "__main__":
    main()
