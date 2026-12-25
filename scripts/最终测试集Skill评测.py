"""用固定 1000 题最终测试集评测指定客户端已完成的六档 Skill。

默认只读检查，不读取密钥、不写正式结果、不调用模型。
加 --live 才执行 Step-5 评测；中断后用相同命令续跑。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import 同题数据量敏感性实验 as shared
from src.client.assessment.model import ModelError
from src.client.training.sqlite_grader import SQLiteGrader

base = shared.base
TEST = ROOT / "dataset/buyer/test"
TEST_DB_ROOT = TEST / "databases"
SOURCE_BATCH = ROOT / "records/同题数据量敏感性实验/client_1-client_2-client_3-client_4-client_5-client_6-client_7-client_8-client_9-client_10_seed42"
OUTPUT = ROOT / "records/最终测试集Skill评测/client_5-client_9-client_6_1000题"
CLIENTS = ("client_5", "client_9", "client_6")
SIZES = shared.ROUND_SIZES
GRADING = shared.GRADING


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def answer(plan, gateway, folder: Path, qid: int, skill: str):
    path = folder / f"{qid}.json"
    limit = base.STEP_LIMIT

    def decode(text, usage):
        sql = text.strip()
        if sql.startswith("```") and sql.endswith("```"):
            sql = "\n".join(sql.splitlines()[1:-1]).strip()
        return {"question_id": qid, "skill_sha256": base.digest(skill), "sql": sql}

    try:
        record = shared.request(
            path, plan, gateway, "step-5", shared.answer_messages(plan, qid, skill), limit, decode
        )
    except RuntimeError as exc:
        cause = exc.__cause__
        if not isinstance(cause, ModelError) or str(cause) != "模型输出被截断":
            raise
        previous = base.read_json(path) if path.exists() else {}
        record = {
            "model": plan.models["step-5"]["model"],
            "request_sha256": base.fingerprint(
                [plan.models["step-5"], shared.answer_messages(plan, qid, skill), limit]
            ),
            "attempts": [],
            **previous,
            "question_id": qid,
            "skill_sha256": base.digest(skill),
            "sql": "",
            "is_correct": False,
            "execution_error": "模型输出被截断",
            "request_failed": True,
            "completed": True,
        }
        base.save(path, record)
    if record["question_id"] != qid or record["skill_sha256"] != base.digest(skill):
        raise ValueError(f"答题记录与题单或输入 Skill 不符 {path}")
    if "is_correct" not in record:
        result = SQLiteGrader(**GRADING).grade(plan.questions[qid], record["sql"], TEST_DB_ROOT)
        error = result.grader_error
        if error and error.startswith("参考 SQL"):
            raise RuntimeError(f"本地判分未完成，未记错、未换题，修复后可续跑 {path}，{error}")
        record.update(is_correct=result.is_correct, execution_error=error)
        base.save(path, record)
    return record


@cache
def load_arms():
    source_plan = shared.make_plan()
    source_plan.allow_over_limit_after_edits = True
    if source_plan.folder != SOURCE_BATCH:
        raise ValueError("源批次目录与冻结客户端名单不一致")
    arms = shared.read_arms(source_plan, clients=list(CLIENTS))
    expected = [(cid, size) for cid in CLIENTS for size in SIZES]
    if [(summary["client"], summary["size"]) for summary, _ in arms] != expected:
        raise ValueError("源批次 Skill 数量、客户端或题量档不符")
    return arms


def evaluate(plan, gateway, arms, workers):
    ids = plan.manifest["schedule"]["validation"]
    summary_path = plan.folder / "汇总.csv"
    fields = [
        "客户端", "生成模型", "每轮题量", "累计训练题数", "Skill正文Token", "精简次数",
        "验证模型", "验证题数", "正确题数", "执行正确率(%)", "简单正确数", "中等正确数",
        "挑战正确数", "测试题单_SHA256", "Skill_SHA256", "输入Token", "缓存输入Token",
        "输出Token", "请求次数",
    ]
    previous_rows = []
    if summary_path.exists():
        with summary_path.open(encoding="utf-8-sig", newline="") as f:
            previous_rows = list(csv.DictReader(f))
    rows_by_key = {(row["客户端"], int(row["每轮题量"])): row for row in previous_rows}
    if len(rows_by_key) != len(previous_rows):
        raise ValueError("现有汇总表存在重复客户端或题量档")
    for summary, skill in arms:
        cid, size = summary["client"], summary["size"]
        directory = plan.folder / "evaluation" / f"{cid}_d{size:02}"

        def solve(qid):
            try:
                return answer(plan, gateway, directory, qid, skill)
            except Exception as exc:
                path = directory / f"{qid}.json"
                record = base.read_json(path) if path.exists() else {
                    "question_id": qid,
                    "skill_sha256": base.digest(skill),
                    "completed": False,
                    "attempts": [],
                }
                record["technical_error"] = str(exc)
                if path.exists():
                    base.save(path, record)
                return record

        for retry_round in range(3):
            answers_by_id = {}
            logged_batches = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(solve, qid): qid for qid in ids}
                for future in as_completed(futures):
                    qid = futures[future]
                    answers_by_id[qid] = future.result()
                    graded = sum(
                        bool(record.get("completed")) and isinstance(record.get("is_correct"), bool)
                        for record in answers_by_id.values()
                    )
                    while graded // 100 > logged_batches:
                        logged_batches += 1
                        print(
                            f"最终测试 {cid} {size}题档，已判分 {logged_batches * 100}/{len(ids)}",
                            flush=True,
                        )
            answers = [answers_by_id[qid] for qid in ids]
            incomplete = [
                qid for qid, record in zip(ids, answers)
                if not record.get("completed") or not isinstance(record.get("is_correct"), bool)
            ]
            if not incomplete:
                break
            if retry_round < 2:
                print(f"最终测试 {cid} {size}题档有 {len(incomplete)} 题技术故障，保留进度后补齐", flush=True)
                time.sleep(5 * (retry_round + 1))
        if incomplete:
            raise RuntimeError(f"最终测试仍有技术故障，未改分母，可续跑 {directory}")
        shared.check_answers(plan, "step-5", answers, ids, skill)
        correct = sum(record["is_correct"] for record in answers)
        by_difficulty = {
            difficulty: sum(
                record["is_correct"] and plan.questions[qid]["difficulty"] == difficulty
                for qid, record in zip(ids, answers)
            )
            for difficulty in ("simple", "moderate", "challenging")
        }
        usage = base.usage_summary(answers)
        base.save(directory / "summary.json", {
            "question_ids": ids,
            "skill_sha256": base.digest(skill),
            "model": "step-5",
            "correct": correct,
            "total": len(ids),
            "correct_by_difficulty": by_difficulty,
            "usage": usage,
        })
        row = {
            "客户端": cid,
            "生成模型": summary["model"],
            "每轮题量": size,
            "累计训练题数": summary["training_questions"],
            "Skill正文Token": summary["skill_tokens"],
            "精简次数": sum(item["edits"] for item in summary["rounds"]),
            "验证模型": "step-5",
            "验证题数": len(ids),
            "正确题数": correct,
            "执行正确率(%)": 100 * correct / len(ids),
            "简单正确数": by_difficulty["simple"],
            "中等正确数": by_difficulty["moderate"],
            "挑战正确数": by_difficulty["challenging"],
            "测试题单_SHA256": base.fingerprint(ids),
            "Skill_SHA256": base.digest(skill),
            "输入Token": usage["input_tokens"],
            "缓存输入Token": usage["cached_input_tokens"],
            "输出Token": usage["output_tokens"],
            "请求次数": usage["call_count"],
        }
        rows_by_key[(cid, size)] = row
        rows = sorted(rows_by_key.values(), key=lambda item: (int(item["客户端"].split("_")[1]), int(item["每轮题量"])))
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        base.write_text(summary_path, "\ufeff" + buffer.getvalue())
        print(f"最终测试 {cid} {size}题档，答对 {correct}/{len(ids)}", flush=True)


def build_test_plan() -> shared.Plan:
    report = base.read_json(TEST / "manifest.json")
    for name in ("inputs.jsonl", "test.jsonl"):
        if file_sha256(TEST / name) != report["sha256"][name]:
            raise ValueError(f"最终测试集文件与冻结清单不符 {name}")
    inputs = read_jsonl(TEST / "inputs.jsonl")
    answers = read_jsonl(TEST / "test.jsonl")
    ids = [row["question_id"] for row in inputs]
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise ValueError("最终测试集必须为 1000 个唯一题号")
    if ids != [row["question_id"] for row in answers]:
        raise ValueError("作答输入与参考答案的题号或顺序不一致")
    questions = {}
    for source, answer in zip(inputs, answers):
        if any(source[key] != answer[key] for key in ("question_id", "db_id", "question", "evidence")):
            raise ValueError(f"作答输入与参考答案内容不一致 {source['question_id']}")
        questions[source["question_id"]] = answer
    schemas = {}
    for db in sorted({row["db_id"] for row in answers}):
        folder = TEST_DB_ROOT / db
        if not (folder / f"{db}.sqlite").is_file():
            raise FileNotFoundError(f"缺少最终测试数据库 {db}")
        schemas[db] = (folder / "schema.sql").read_text(encoding="utf-8")
    source_plan = shared.make_plan()
    manifest = {
        "protocol": "final-test-sql-v1",
        "clients": list(CLIENTS),
        "sizes": list(SIZES),
        "source_batch": str(SOURCE_BATCH.relative_to(ROOT)),
        "skills": [
            {
                "client": summary["client"],
                "size": summary["size"],
                "model": summary["model"],
                "skill_tokens": summary["skill_tokens"],
                "skill_sha256": base.digest(skill),
            }
            for summary, skill in load_arms()
        ],
        "test_dir": str(TEST.relative_to(ROOT)),
        "test_manifest_sha256": file_sha256(TEST / "manifest.json"),
        "test_files_sha256": report["sha256"],
        "schemas_sha256": base.fingerprint({db: base.digest(text) for db, text in schemas.items()}),
        "schedule": {"validation": ids},
        "models": {"step-5": source_plan.models["step-5"]["model"]},
        "settings_sha256": base.fingerprint({"step-5": source_plan.models["step-5"]}),
        "prompts": {"作答": source_plan.manifest["prompts"]["作答"]},
        "evaluation": {"model": "step-5", "temperature": 0, "reasoning_effort": "low"},
        "grading": GRADING,
        "limits": {"evaluate": base.STEP_LIMIT, "hard": base.HARD_LIMIT, "empty_retries": shared.EMPTY_RETRIES},
    }
    return shared.Plan(
        folder=OUTPUT,
        manifest=manifest,
        models={"step-5": source_plan.models["step-5"]},
        questions=questions,
        schemas=schemas,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3, help="Step-5 并发数")
    parser.add_argument("--live", action="store_true", help="正式请求模型并保存结果，会产生费用")
    args = parser.parse_args(argv)
    plan = build_test_plan()
    arms = load_arms()
    print(f"最终测试集：{len(plan.manifest['schedule']['validation'])} 题，{len(plan.schemas)} 个数据库")
    print(f"待评测 Skill：{len(arms)} 份，客户端 {', '.join(CLIENTS)}，每端六档")
    for summary, skill in arms:
        print(
            f"{summary['client']} {summary['size']}题档：{summary['model']}，"
            f"Skill {summary['skill_tokens']} token，SHA256 {base.digest(skill)[:12]}"
        )
    print("Step-5：temperature=0，reasoning_effort=low；作答提示词与昨晚一致。")
    if not args.live:
        print("仅预览，没有调用模型或写入实验记录。")
        return
    path = plan.folder / "manifest.json"
    if path.exists():
        if base.read_json(path) != plan.manifest:
            parser.error("批次题单、配置、提示词或 Skill 来源已变化，拒绝混用旧记录")
    elif plan.folder.exists() and any(plan.folder.iterdir()):
        parser.error("输出目录已有内容但缺少清单，拒绝覆盖")
    from src.common.model_client import TrainingGateway

    gateway = TrainingGateway([plan.models["step-5"]], 120, ROOT / ".env")
    if not path.exists():
        base.save(path, plan.manifest)
    evaluate(plan, gateway, arms, args.workers)
    for summary, skill in arms:
        directory = plan.folder / "evaluation" / f"{summary['client']}_d{summary['size']:02}"
        result = base.read_json(directory / "summary.json")
        records = [base.read_json(directory / f"{qid}.json") for qid in plan.manifest["schedule"]["validation"]]
        if (
            result["total"] != 1000
            or result["correct"] != sum(record["is_correct"] for record in records)
            or any(not record.get("completed") or not isinstance(record.get("is_correct"), bool) for record in records)
        ):
            raise RuntimeError(f"最终产物核验失败 {directory}")
    print(f"全部完成：{len(arms)} 份 Skill，{len(arms) * 1000} 题；汇总 {plan.folder / '汇总.csv'}")


if __name__ == "__main__":
    main()

