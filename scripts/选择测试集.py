"""从修订版 BIRD Dev 构建固定的 1000 题跨库测试集，不调用模型。"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict

from 准备测试库 import DATA, TEST, DEV, DEV_SHA, URL, get_db, put
from 划分数据 import normalize, largest_remainder
from 验证数据 import read_jsonl, file_sha256

SEED = 42
SIZE = 1000
FEATURES = ("join", "aggregate", "group_by", "order_by", "limit", "subquery",
            "case", "distinct", "having", "where", "multiple_joins", "cast",
            "date_time", "like", "with", "window", "set_operator")
# 屏蔽字符串、带引号的标识符与注释，避免把其中的 SQL 关键字算作操作。
QUOTED = re.compile(r"""'(?:''|[^'])*'|"(?:""|[^"])*"|\x60[^\x60]*\x60|\[[^\]]*\]|--[^\n]*|/\*.*?\*/""", re.S)


def signature(sql):
    s = " ".join(QUOTED.sub(" ", sql.upper()).split())

    def has(pattern):
        return int(bool(re.search(pattern, s)))

    return (
        has(r"\bJOIN\b"), has(r"\b(?:COUNT|SUM|AVG|MAX|MIN|TOTAL|GROUP_CONCAT)\s*\("),
        has(r"\bGROUP BY\b"), has(r"\bORDER BY\b"), has(r"\bLIMIT\b"),
        has(r"\(\s*SELECT\b"), has(r"\bCASE\b"), has(r"\bDISTINCT\b"),
        has(r"\bHAVING\b"), has(r"\bWHERE\b"), int(len(re.findall(r"\bJOIN\b", s)) >= 2),
        has(r"\bCAST\s*\("), has(r"\b(?:STRFTIME|DATE|TIME|DATETIME|JULIANDAY|UNIXEPOCH)\s*\("),
        has(r"\bLIKE\b"), has(r"\bWITH\b"), has(r"\bOVER\s*\("),
        has(r"\b(?:UNION|EXCEPT|INTERSECT)\b"),
    )


def summarize(rows):
    counts = [sum(c) for c in zip(*(signature(r["SQL"]) for r in rows))]
    return {"count": len(rows), "features": dict(zip(FEATURES, counts)),
            "databases": dict(sorted(Counter(r["db_id"] for r in rows).items())),
            "difficulty": dict(Counter(r["difficulty"] for r in rows if "difficulty" in r))}


def verify_inputs():
    manifest = json.loads((DATA / "bird23_split_manifest.json").read_bytes())
    clients = []
    hashes = {}
    for entry in manifest["clients"]:
        path = DATA / entry["path"].replace("\\", "/")
        rows = read_jsonl(path)
        if len(rows) != 500 or file_sha256(path) != entry["sha256"]:
            raise ValueError(f"训练文件与清单不符 {path}")
        hashes[path.parent.name] = entry["sha256"]
        clients.extend(rows)
    if len(clients) != 5000 or len(set(r["question_id"] for r in clients)) != len(clients):
        raise ValueError("客户端训练题量或题号异常")
    audit = json.loads((TEST / "dev_execution.json").read_bytes())
    if file_sha256(DEV) != DEV_SHA or audit["source_sha256"] != DEV_SHA:
        raise ValueError("参考 SQL 执行报告和题库版本不匹配")
    dev = json.loads(DEV.read_bytes())
    if {r["db_id"] for r in dev} & {r["db_id"] for r in clients}:
        raise ValueError("训练和测试存在同名数据库")
    results = {}
    for db, item in audit["databases"].items():
        if file_sha256(get_db(db)) != item["sha256"]:
            raise ValueError(f"测试库内容发生变化 {db}")
        results.update({(db, int(k)): v for k, v in item["results"].items()})
    if len(results) != 1534 or len(dev) != 1534:
        raise ValueError("执行记录不完整")
    return clients, hashes, dev, results


def eligible_rows(dev, results, train):
    known = Counter(signature(r["SQL"]) for r in train)
    q_seen = {normalize(r["question"]) for r in train}
    sql_seen = {normalize(r["SQL"]) for r in train}
    eligible, excluded = [], defaultdict(list)
    for row in dev:
        qid, db = row["question_id"], row["db_id"]
        q, sql = normalize(row["question"]), normalize(row["SQL"])
        outcome = results[db, qid]
        if not outcome["ok"] or not outcome["rows"]:
            reason = "execution_failed_or_empty"
        elif signature(row["SQL"]) not in known:
            reason = "unseen_operation_combination"
        elif q in q_seen or sql in sql_seen:
            reason = "duplicate_question_or_sql"
        else:
            eligible.append(row)
            q_seen.add(q)
            sql_seen.add(sql)
            continue
        excluded[reason].append(qid)
    return eligible, excluded, known


def choose(pool, training):
    """固定每库每档难度的配额，只在同一层内交换，降低操作占比偏差。"""
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for r in pool:
        strata[r["db_id"], r["difficulty"]].append(r["question_id"])
    if len(pool) < SIZE:
        raise ValueError("可用于测试的题量不足")
    quotas = largest_remainder({k: len(v) for k, v in strata.items()}, SIZE)
    bits = {r["question_id"]: signature(r["SQL"]) for r in pool}
    groups = []
    for key in sorted(strata):
        ids = strata[key]
        rng.shuffle(ids)
        groups.append((ids[:quotas[key]], ids[quotas[key]:]))
    # 用整数计算误差。目标为测试集每种操作所占比例接近训练集。
    n = len(training)
    target = list(summarize(training)["features"].values())
    gaps = [n * sum(bits[q][j] for yes, _ in groups for q in yes) - SIZE * t
            for j, t in enumerate(target)]
    while True:
        best = 0
        for yes, no in groups:
            for i, a in enumerate(yes):
                for j, b in enumerate(no):
                    diff = [(k, n * (v-u)) for k, (u, v) in enumerate(zip(bits[a], bits[b])) if u != v]
                    loss = sum(d * (2*gaps[k] + d) for k, d in diff)
                    if loss < best:
                        best, swap = loss, (yes, no, i, j, diff)
        if best == 0:
            break
        yes, no, i, j, diff = swap
        yes[i], no[j] = no[j], yes[i]
        for k, d in diff:
            gaps[k] += d
    ids = {idx for selected, _ in groups for idx in selected}
    chosen = [r for r in pool if r["question_id"] in ids]
    rng.shuffle(chosen)
    return chosen


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for r in rows).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只核对已有结果，不写入")
    args = parser.parse_args()
    train, hashes, dev, results = verify_inputs()
    pool, excluded, known = eligible_rows(dev, results, train)
    chosen = choose(pool, train)
    if (len(chosen) != SIZE or len({r["db_id"] for r in chosen}) != 11 or
            len({normalize(r["question"]) for r in chosen}) != SIZE or
            len({normalize(r["SQL"]) for r in chosen}) != SIZE):
        raise ValueError("题量、数据库覆盖或去重检查不通过")
    # 训练源文件使用 1..6601。单独保存官方 Dev 题号以便追溯。
    test = [{"question_id": 6602 + r["question_id"], "bird_question_id": r["question_id"],
             **{k: r[k] for k in ("db_id", "question", "evidence", "SQL", "difficulty")}}
            for r in chosen]
    inputs = [{k: r[k] for k in ("question_id", "db_id", "question", "evidence")} for r in test]
    supports = {r["question_id"]: known[signature(r["SQL"])] for r in test}
    report = {"source": URL, "source_sha256": DEV_SHA, "seed": SEED,
              "client_sha256": hashes, "dev": summarize(dev), "train": summarize(train),
              "eligible": summarize(pool), "test": summarize(test),
              "exclusions_before_sampling": excluded,
              "sampled_out": len(pool)-SIZE, "test_id_offset": 6602,
              "same_feature_combination_in_training": supports,
              "distinct_test_combinations": len({signature(r["SQL"]) for r in test}),
              "test_sql_executed": sum(results[r["db_id"], r["bird_question_id"]]["ok"] for r in test)}
    files = {"test.jsonl": jsonl(test), "inputs.jsonl": jsonl(inputs)}
    report["sha256"] = {p: hashlib.sha256(v).hexdigest() for p, v in files.items()}
    files["manifest.json"] = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode()
    for name, content in files.items():
        if args.check:
            if (TEST / name).read_bytes() != content:
                raise ValueError(f"现有测试集与复现结果不一致 {name}")
        else:
            put(TEST / name, content)
    print("各阶段题量", len(dev), len(pool), len(test))
    print("未入候选原因", {k: len(v) for k,v in excluded.items()})
    print("测试集", report["test"])
    print("操作组合数", report["distinct_test_combinations"], "训练支持题量下限", min(supports.values()))


if __name__ == "__main__":
    main()
