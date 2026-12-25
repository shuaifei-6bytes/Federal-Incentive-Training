"""选择并写入买方反思训练题和验证题，不修改现有 SQL 数据。"""
import argparse
import collections
import hashlib
import json
import random
import shutil
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "dataset" / "source" / "spreadsheetbench"
BUYER = ROOT / "dataset" / "buyer"
SEED = 42
TYPES = ["Cell-Level Manipulation", "Sheet-Level Manipulation"]
VALIDATION_REPLACEMENTS = {
    "73-45": "359-21",  # 原题的局部文字高亮无法按单元格值判分。
    "146-49": "384-4",  # 原题输出过长，替换为同类型小题。
}


def sha256(path):
    value = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def operation(row):
    text = row["instruction"].lower()
    if any(key in text for key in ["macro", "vba", "power query", "automatically"]):
        return "automation"
    if any(key in text for key in ["format", "color", "bold", "font", "align", "highlight", "shade", "border", "width", "height"]):
        return "formatting"
    if any(key in text for key in ["split", "extract", "separate", "delimiter", "text to columns", "substring", "left(", "right(", "mid("]):
        return "extraction"
    if any(key in text for key in ["sum", "average", "count", "aggregate", "summary", "summarize", "pivot", "group by", "total"]):
        return "aggregation"
    if any(key in text for key in ["sort", "filter", "rank", "top ", "highest", "lowest", "duplicate"]):
        return "sort_filter"
    if any(key in text for key in ["formula", "calculate", "if(", "vlookup", "xlookup", "index", "match", "sumif", "sumifs", "countif"]):
        return "formula"
    return "other"


def valid(row, source):
    return (source / row["init_xlsx"]).is_file() and (source / row["golden_xlsx"]).is_file()


def pick(rows, count, source, seed):
    rng = random.Random(seed)
    rows = [dict(row) for row in rows if valid(row, source)]
    for row in rows:
        row["_operation"] = operation(row)
    lengths = sorted(len(row["instruction"]) for row in rows)
    cuts = [lengths[len(lengths) // 4], lengths[len(lengths) // 2], lengths[3 * len(lengths) // 4]]
    for row in rows:
        row["_length_quartile"] = sum(len(row["instruction"]) > cut for cut in cuts)

    type_counts = collections.Counter(row["instruction_type"] for row in rows)
    first = round(count * type_counts[TYPES[0]] / len(rows))
    quotas = {TYPES[0]: first, TYPES[1]: count - first}
    selected = []
    for instruction_type, quota in quotas.items():
        pool = [row for row in rows if row["instruction_type"] == instruction_type]
        rng.shuffle(pool)
        length_counts = collections.Counter(row["_length_quartile"] for row in pool)
        exact = {key: quota * value / len(pool) for key, value in length_counts.items()}
        length_quotas = {key: int(value) for key, value in exact.items()}
        remainder = quota - sum(length_quotas.values())
        for key in sorted(length_counts, key=lambda item: (-(exact[item] - length_quotas[item]), item))[:remainder]:
            length_quotas[key] += 1
        for length_quartile, amount in length_quotas.items():
            candidates = [row for row in pool if row["_length_quartile"] == length_quartile]
            rng.shuffle(candidates)
            by_operation = collections.defaultdict(list)
            for row in candidates:
                by_operation[row["_operation"]].append(row)
            chosen = []
            operations = sorted(by_operation)
            rng.shuffle(operations)
            for name in operations:
                if len(chosen) >= amount:
                    break
                chosen.append(by_operation[name].pop(0))
            rest = [row for name in operations for row in by_operation[name]]
            rng.shuffle(rest)
            chosen.extend(rest[:amount - len(chosen)])
            selected.extend(chosen)
    rng.shuffle(selected)
    if len(selected) != count:
        raise RuntimeError(f"选题数量不符，需要 {count}，实际 {len(selected)}")
    return selected


def clean(row):
    return {key: value for key, value in row.items() if not key.startswith("_")}


def select_validation(test_source, source):
    # 先按原种子和配额抽题，再原位替换，避免改变其余 99 题的题号。
    selected = pick(test_source, 100, source, SEED)
    lookup = {row["id"]: row for row in test_source}
    for index, row in enumerate(selected):
        replacement = VALIDATION_REPLACEMENTS.get(row["id"])
        if replacement:
            selected[index] = lookup[replacement]
    if len({row["id"] for row in selected}) != len(selected):
        raise ValueError("验证题替换后出现重复题目")
    return selected


def visible(row, question_id):
    return {
        "question_id": question_id,
        "id": row["id"],
        "instruction": row["instruction"],
        "instruction_type": row["instruction_type"],
        "answer_sheet": row["answer_sheet"],
        "answer_position": row["answer_position"],
        "init_xlsx": row["init_xlsx"],
    }


def stats(rows):
    lengths = [len(row["instruction"]) for row in rows]
    return {
        "count": len(rows),
        "instruction_types": dict(collections.Counter(row["instruction_type"] for row in rows)),
        "operations": dict(collections.Counter(operation(row) for row in rows)),
        "instruction_chars_mean": round(statistics.mean(lengths), 3),
        "instruction_chars_median": statistics.median(lengths),
        "instruction_chars_min": min(lengths),
        "instruction_chars_max": max(lengths),
    }


def copy_workbooks(rows, source, target):
    inventory = {}
    for row in rows:
        folder = target / "spreadsheets" / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        for key in ["init_xlsx", "golden_xlsx"]:
            source_path = source / row[key]
            target_path = folder / source_path.name
            shutil.copy2(source_path, target_path)
            if sha256(source_path) != sha256(target_path):
                raise RuntimeError(f"复制后哈希不符：{target_path}")
            with zipfile.ZipFile(target_path) as archive:
                bad = archive.testzip()
                if bad is not None:
                    raise RuntimeError(f"Excel 文件损坏：{target_path}，错误项 {bad}")
            inventory[target_path.relative_to(target).as_posix()] = {
                "size": target_path.stat().st_size,
                "sha256": sha256(target_path),
            }
    return inventory


def manifest(source, train_rows, validation_rows, train_inventory, validation_inventory):
    return {
        "benchmark": "SpreadsheetBench",
        "purpose": "买方跨领域反思能力训练与验证，不参与 SQL 联邦训练",
        "source": {
            "local_path": str(source),
            "upstream": "https://huggingface.co/datasets/KAKA22/SpreadsheetBench",
            "source_revision": "ab0b742b0fc95b946f212d80ac7771b5531272e4",
            "source_file": "spreadsheetbench_verified_400.tar.gz",
            "train_jsonl_sha256": sha256(source / "train.jsonl"),
            "test_jsonl_sha256": sha256(source / "test.jsonl"),
        },
        "seed": SEED,
        "selection": "按任务类型比例分配名额，再在类型内按题面长度四分位和操作类别分层，随机种子 42",
        "validation_replacements": VALIDATION_REPLACEMENTS,
        "reflection": {
            **stats(train_rows),
            "ids": [row["id"] for row in train_rows],
            "files": train_inventory,
        },
        "validation": {
            **stats(validation_rows),
            "ids": [row["id"] for row in validation_rows],
            "files": validation_inventory,
        },
        "overlap_ids": sorted({row["id"] for row in train_rows} & {row["id"] for row in validation_rows}),
    }


def write_readme(path, title, rows, answer_name):
    content = f"""# {title}

本目录使用 SpreadsheetBench 的真实 Excel 操作题，用于买方评估客户端反思总结能力。它与 SQL 训练集、买方最终 SQL 测试集相互独立。

## 文件说明

- inputs.jsonl：作答端可见的 {len(rows)} 道题，包含初始工作簿路径，不包含标准答案工作簿。
- {answer_name}：判分端使用的 {len(rows)} 道完整题目，包含 golden.xlsx 路径和目标区域。
- spreadsheets/<id>/init.xlsx：初始 Excel 文件。
- spreadsheets/<id>/golden.xlsx：标准答案 Excel 文件，只交给判分程序。
- manifest.json：来源、随机种子、选题分布和文件哈希。

## 判分方式

作答端只能读取 inputs.jsonl 和 init.xlsx。判分端按 question_id 配对结果，在指定 answer_sheet 和 answer_position 区域比较输出工作簿与 golden.xlsx。golden.xlsx 不得进入作答模型或反思模块的上下文。

## 选题规则

随机种子为 42。先按 Cell-Level Manipulation 与 Sheet-Level Manipulation 的原始比例分配名额，再按题面长度四分位和操作类别分层抽样。训练与验证题号不重叠，所有 Excel 文件均通过 ZIP 完整性检查。
"""
    if answer_name == "validation.jsonl":
        content += """
## 评估适配

第 69 题原题 73-45 要求高亮部分文字，无法按单元格值判分。换用同一测试集、同类型、同题面长度分组的 359-21，保持其余题号不变。第 76 题 178-22 要求将筛选结果写入 Sheet2，作答时在工作簿副本内创建空白 Sheet2，原始工作簿不变。
"""
    path.write_text(content, encoding="utf-8")


def prepare(source):
    train_source = load_jsonl(source / "train.jsonl")
    test_source = load_jsonl(source / "test.jsonl")
    train_rows = pick(train_source, 20, source, SEED)
    validation_rows = select_validation(test_source, source)
    if {row["id"] for row in train_rows} & {row["id"] for row in validation_rows}:
        raise RuntimeError("训练与验证题号出现重叠")

    reflection = BUYER / "reflection"
    validation = BUYER / "validation"
    for target in [reflection, validation]:
        if target.exists() and any(target.iterdir()):
            raise RuntimeError(f"目标目录非空，拒绝覆盖：{target}")
        target.mkdir(parents=True, exist_ok=True)

    reflection_full = []
    reflection_visible = []
    for index, row in enumerate(train_rows, 1):
        question_id = f"buyer_reflection_{index:04d}"
        full = {"question_id": question_id, **clean(row)}
        reflection_full.append(full)
        reflection_visible.append(visible(row, question_id))
    write_jsonl(reflection / "train.jsonl", reflection_full)
    write_jsonl(reflection / "inputs.jsonl", reflection_visible)
    train_inventory = copy_workbooks(train_rows, source, reflection)
    (reflection / "manifest.json").write_text(json.dumps(manifest(source, train_rows, validation_rows, train_inventory, {}), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_readme(reflection / "使用说明.md", "买方反思训练题", train_rows, "train.jsonl")

    validation_full = []
    validation_visible = []
    for index, row in enumerate(validation_rows, 1):
        question_id = f"buyer_validation_{index:04d}"
        full = {"question_id": question_id, **clean(row)}
        validation_full.append(full)
        validation_visible.append(visible(row, question_id))
    write_jsonl(validation / "inputs.jsonl", validation_visible)
    write_jsonl(validation / "validation.jsonl", validation_full)
    validation_inventory = copy_workbooks(validation_rows, source, validation)
    (validation / "manifest.json").write_text(json.dumps(manifest(source, train_rows, validation_rows, {}, validation_inventory), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_readme(validation / "使用说明.md", "买方反思验证题", validation_rows, "validation.jsonl")
    print(json.dumps({
        "reflection": stats(train_rows),
        "validation": stats(validation_rows),
        "overlap_ids": [],
        "reflection_path": str(reflection),
        "validation_path": str(validation),
    }, ensure_ascii=False))


def check(source):
    errors = []
    for name, filename, expected in [("reflection", "train.jsonl", 20), ("validation", "validation.jsonl", 100)]:
        target = BUYER / name
        rows = load_jsonl(target / filename)
        visible_rows = load_jsonl(target / "inputs.jsonl")
        if len(rows) != expected or len(visible_rows) != expected:
            errors.append(f"{name} 题量不符")
        if visible_rows != [visible(row, row["question_id"]) for row in rows]:
            errors.append(f"{name} 的作答题与判分题不匹配，或含额外字段")
        saved = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        inventory = saved[name]["files"]
        if len({row["id"] for row in rows}) != len(rows):
            errors.append(f"{name} 有重复来源题号")
        for row in rows:
            for key in ["init_xlsx", "golden_xlsx"]:
                path = target / "spreadsheets" / row["id"] / Path(row[key]).name
                if not path.is_file():
                    errors.append(f"缺少文件：{path}")
                else:
                    if sha256(path) != inventory.get(row[key], {}).get("sha256"):
                        errors.append(f"工作簿与清单哈希不一致：{path}")
                    with zipfile.ZipFile(path) as archive:
                        if archive.testzip() is not None:
                            errors.append(f"Excel 文件损坏：{path}")
        if [row["id"] for row in rows] != saved[name]["ids"]:
            errors.append(f"{name} 题单与清单不一致")
        if name == "validation":
            for old, new in VALIDATION_REPLACEMENTS.items():
                if old in saved[name]["ids"] or new not in saved[name]["ids"]:
                    errors.append(f"验证题替换未生效：{old} -> {new}")
    train_ids = {row["id"] for row in load_jsonl(BUYER / "reflection" / "train.jsonl")}
    validation_ids = {row["id"] for row in load_jsonl(BUYER / "validation" / "validation.jsonl")}
    if train_ids & validation_ids:
        errors.append("反思训练题与验证题重叠")
    print(json.dumps({"ok": not errors, "errors": errors}, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description="准备买方 SpreadsheetBench 反思训练题和验证题")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="已有 SpreadsheetBench 数据目录")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="写入空目录，存在内容时拒绝覆盖")
    mode.add_argument("--check", action="store_true", help="核验已写入数据")
    args = parser.parse_args()
    source = args.source.resolve()
    if args.write:
        prepare(source)
    else:
        check(source)


if __name__ == "__main__":
    main()
