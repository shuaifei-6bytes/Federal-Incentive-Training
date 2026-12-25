"""把原验证集结果与替换题结果合并成最终100题结果。"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.client.assessment.runner import TokenUsage


def 读json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def 写json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--原结果", required=True, type=Path)
    parser.add_argument("--替换题结果", required=True, type=Path)
    parser.add_argument("--输出目录", required=True, type=Path)
    parser.add_argument("--替换题号", default="buyer_validation_0004")
    args = parser.parse_args()
    original = args.原结果 if args.原结果.is_absolute() else ROOT / args.原结果
    replacement = args.替换题结果 if args.替换题结果.is_absolute() else ROOT / args.替换题结果
    output = args.输出目录 if args.输出目录.is_absolute() else ROOT / args.输出目录
    if output.exists():
        raise ValueError(f"输出目录已存在：{output}")
    output.mkdir(parents=True)

    original_manifest = 读json(original / "run.json")
    replacement_manifest = 读json(replacement / "run.json")
    if original_manifest["model"] != replacement_manifest["model"]:
        raise ValueError("两次运行的服务器模型配置不一致")
    if replacement_manifest["question_ids"] != [args.替换题号]:
        raise ValueError("替换题结果不是单题结果")

    question_dir = output / "questions"
    question_dir.mkdir()
    records = []
    for path in sorted((original / "questions").glob("buyer_validation_*.json")):
        if path.stem == args.替换题号:
            continue
        record = 读json(path)
        if record.get("status") != "completed":
            raise ValueError(f"原结果仍有未完成题目：{path.name}")
        shutil.copy2(path, question_dir / path.name)
        records.append(record)
    replacement_record = 读json(replacement / "questions" / f"{args.替换题号}.json")
    if replacement_record.get("status") != "completed":
        raise ValueError("替换题未完成")
    shutil.copy2(
        replacement / "questions" / f"{args.替换题号}.json",
        question_dir / f"{args.替换题号}.json",
    )
    records.append(replacement_record)
    records.sort(key=lambda r: r["question_id"])
    if len(records) != 100:
        raise ValueError(f"合并后题量不是100：{len(records)}")

    usage = TokenUsage()
    for record in records:
        usage.add(TokenUsage(**record["token_usage"]))
    correct = sum(r["is_correct"] is True for r in records)
    summary = {
        "model": original_manifest["model"]["model"],
        "temperature": original_manifest["temperature"],
        "status": "completed",
        "total_questions": 100,
        "completed_questions": 100,
        "correct_questions": correct,
        "accuracy": correct / 100,
        "failed_questions": [],
        "replaced_question": args.替换题号,
        "original_result": str(original),
        "replacement_result": str(replacement),
        "token_usage": {
            "input_tokens": usage.input_tokens,
            "cached_input_tokens": usage.cached_input_tokens,
            "billable_input_tokens": usage.billable_input_tokens,
            "output_tokens": usage.output_tokens,
            "raw_total_tokens": usage.raw_total_tokens,
            "effective_total_tokens": usage.effective_total_tokens,
            "call_count": usage.call_count,
        },
    }
    写json(output / "summary.json", summary)
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question_id", "status", "is_correct", "attempts", "error"])
        for record in records:
            writer.writerow(
                [
                    record["question_id"],
                    record["status"],
                    record["is_correct"],
                    record["attempts"],
                    record["error"],
                ]
            )
    写json(
        output / "run.json",
        {
            "version": 1,
            "merged": True,
            "original_manifest": original_manifest,
            "replacement_manifest": replacement_manifest,
            "question_ids": [r["question_id"] for r in records],
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"最终产物：{output}")


if __name__ == "__main__":
    main()
