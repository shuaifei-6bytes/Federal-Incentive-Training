"""让 step-5 串行、独立地评测十份 Skill，每次只加载一份。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dotenv import dotenv_values
from src.client.assessment.grader import SpreadsheetGrader
from src.client.assessment.model import ModelError
from src.client.assessment.runner import TokenUsage, load_questions
from src.client.assessment.solver import SpreadsheetSolver
from 运行step5无技能验证 import Step5模型
from 运行能力解耦实验 import 写json, 文件摘要

WORK_MAX_TOKENS = 8192
QUESTION_TIME_LIMIT = 360
CLIENT_IDS = [f"client_{i}" for i in range(1, 11)]
BASELINE_DIR = ROOT / "records/能力解耦验证_100题表格任务/step5无技能验证_低推理强度_20261218_104321"


class 校验技能模型:
    """每次请求都核对用户消息中的 Skill 与当前评测文件完全一致。"""

    def __init__(self, inner, expected_skill: str, expected_sha256: str):
        self.inner = inner
        self.expected_skill = expected_skill
        self.expected_sha256 = expected_sha256
        self.checks = 0

    def chat(self, client, messages, max_tokens, remaining):
        data = json.loads(messages[-1]["content"])
        if data.get("skill") != self.expected_skill:
            raise ModelError("当前请求没有加载预期 Skill", TokenUsage(call_count=1))
        self.checks += 1
        return self.inner.chat(client, messages, max_tokens, remaining)


def 读取配置(skills_dir: Path):
    config = yaml.safe_load((ROOT / "configs/assessment.yaml").read_text(encoding="utf-8"))
    server = yaml.safe_load((ROOT / config["server_assessment"]["server"]).read_text(encoding="utf-8"))["server"]
    if server.get("model") != "step-5":
        raise ValueError(f"服务器模型不是 step-5：{server.get('model')}")
    # 与今天上午 58% 的无 Skill 基准使用相同推理强度。
    server = {**server, "extra_body": {"reasoning_effort": "low"}}
    specs = yaml.safe_load((ROOT / config["clients"]).read_text(encoding="utf-8"))["clients"]
    if {p.name for p in skills_dir.iterdir() if p.is_dir()} != set(CLIENT_IDS):
        raise ValueError("Skill 目录必须恰好包含 client_1 到 client_10")
    inputs = ROOT / config["server_assessment"]["inputs"]
    answers = ROOT / config["server_assessment"]["answers"]
    questions = load_questions(inputs, expected=100)
    return config, server, specs, inputs, answers, questions


def 检查题库一致(inputs: Path, answers: Path, questions: list[dict]) -> None:
    """只核对题单、提示词和请求设置都与今天上午的无 Skill 基准一致。"""
    manifest_path = BASELINE_DIR / "run.json"
    summary_path = BASELINE_DIR / "summary.json"
    if not manifest_path.is_file() or not summary_path.is_file():
        raise ValueError("缺少已完成的 100 题无 Skill 基准题单")
    baseline = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    qids = [q["question_id"] for q in questions]
    if baseline.get("question_ids") != qids or summary.get("question_ids", qids) != qids:
        raise ValueError("当前题单与无 Skill 基准不一致")
    if 文件摘要(inputs) != baseline["inputs_sha256"]:
        raise ValueError("当前题库与无 Skill 基准不一致")
    if 文件摘要(answers) != baseline["answers_sha256"]:
        raise ValueError("当前标准答案与无 Skill 基准不一致")
    prompt = ROOT / baseline["prompt"]
    if baseline["prompt_sha256"] != 文件摘要(prompt):
        raise ValueError("当前提示词与无 Skill 基准不一致")
    expected_settings = {
        "work_max_tokens": WORK_MAX_TOKENS,
        "hard_work_max_tokens": 16384,
        "max_attempts_per_question": 3,
        "time_budget_seconds_per_question": QUESTION_TIME_LIMIT,
    }
    if any(baseline.get(key) != value for key, value in expected_settings.items()):
        raise ValueError("输出上限、重试次数或单题时限与无 Skill 基准不一致")
    if baseline["model"]["extra_body"] != {"reasoning_effort": "low"}:
        raise ValueError("推理强度与无 Skill 基准不一致")
    if summary.get("status") != "completed" or summary.get("total_questions") != 100:
        raise ValueError("无 Skill 基准不是已完成的 100 题")
    backup = inputs.parent / "备份_替换前_20261217_225106"
    old_rows = {
        row["question_id"]: row
        for row in map(json.loads, (backup / inputs.name).read_text(encoding="utf-8").splitlines())
    }
    changed = [qid for qid, row in old_rows.items() if next(q for q in questions if q["question_id"] == qid) != row]
    if changed != ["buyer_validation_0004"]:
        raise ValueError(f"基准建立后的题目变化不符合替换记录：{changed}")


def 检查(skills_dir: Path) -> None:
    config, server, specs, inputs, answers, questions = 读取配置(skills_dir)
    检查题库一致(inputs, answers, questions)
    env = dotenv_values(ROOT / ".env", interpolate=False)
    if not (os.environ.get(server["api_key_env"]) or env.get(server["api_key_env"])):
        raise ValueError(f"未配置 {server['api_key_env']}")
    grader = SpreadsheetGrader(answers)
    for question in questions:
        grader.check_question(question)
    for cid in CLIENT_IDS:
        info = json.loads((skills_dir / cid / "token_usage.json").read_text(encoding="utf-8"))
        if info.get("status") != "completed" or info.get("is_example") is not False:
            raise ValueError(f"{cid} 不是已完成的真实 Skill")
        if info.get("client_id") != cid or info.get("model") != specs[cid]["model"]:
            raise ValueError(f"{cid} 身份或模型不匹配")
    print("检查通过")
    print("模型：step-5")
    print("题量：100 道电子表格题 × 10 份 Skill")
    print("执行方式：客户端串行，客户端内逐题串行")
    print("隔离方式：每次请求只携带当前一份 Skill")
    print(f"单题总时限：{QUESTION_TIME_LIMIT} 秒")
    print("单题最多 3 次模型调用，截断只提高一次输出上限")
    print("提示词：prompts/client/assessment/work.md")
    print("无 Skill 基准：今天上午同一套题和提示词，正确率 58%")
    print("推理强度：low，与基准一致")


def 运行(skills_dir: Path, output: Path, only_clients=None, only_question=None) -> None:
    config, server, specs, inputs, answers, questions = 读取配置(skills_dir)
    检查题库一致(inputs, answers, questions)
    chosen = only_clients or CLIENT_IDS
    if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(CLIENT_IDS):
        raise ValueError("客户端列表为空、重复或非法")
    if only_question:
        questions = [q for q in questions if q["question_id"] == only_question]
        if len(questions) != 1:
            raise ValueError("未找到唯一题目")

    env = dotenv_values(ROOT / ".env", interpolate=False)
    key = os.environ.get(server["api_key_env"]) or env.get(server["api_key_env"])
    if not key:
        raise ValueError(f"未配置 {server['api_key_env']}")

    skill_hashes = {cid: 文件摘要(skills_dir / cid / "skill.md") for cid in chosen}
    prompt = ROOT / config["server_assessment"]["work_prompt"]
    manifest = {
        "version": 1,
        "model": server,
        "serial": True,
        "max_workers": 1,
        "one_skill_per_run": True,
        "fresh_messages_per_question": True,
        "work_max_tokens": WORK_MAX_TOKENS,
        "hard_work_max_tokens": 16384,
        "max_attempts_per_question": 3,
        "question_time_limit": QUESTION_TIME_LIMIT,
        "inputs": str(inputs.relative_to(ROOT)),
        "inputs_sha256": 文件摘要(inputs),
        "answers": str(answers.relative_to(ROOT)),
        "answers_sha256": 文件摘要(answers),
        "question_ids": [q["question_id"] for q in questions],
        "dataset": "SpreadsheetBench validation 100 题，第 4 题为替换题 384-4",
        "baseline_dir": str(BASELINE_DIR.relative_to(ROOT)),
        "prompt": str(prompt.relative_to(ROOT)),
        "prompt_sha256": 文件摘要(prompt),
        "skills": skill_hashes,
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "run.json"
    if manifest_path.is_file():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("实验输入与已有记录不一致，请换一个输出目录")
    else:
        写json(manifest_path, manifest)

    grader = SpreadsheetGrader(answers)
    for question in questions:
        grader.check_question(question)

    overall = {}
    for cid in chosen:
        folder = output / cid
        questions_dir = folder / "questions"
        questions_dir.mkdir(parents=True, exist_ok=True)
        skill_path = skills_dir / cid / "skill.md"
        skill_text = skill_path.read_text(encoding="utf-8-sig")
        (folder / "skill_snapshot.md").write_text(skill_text, encoding="utf-8")
        model = 校验技能模型(
            Step5模型(key, config["request_timeout"], time_budget=QUESTION_TIME_LIMIT),
            skill_text,
            skill_hashes[cid],
        )
        solver = SpreadsheetSolver(
            model,
            grader,
            WORK_MAX_TOKENS,
            config["preview_chars"],
            config["calc_timeout"],
        )
        session = SimpleNamespace(
            client_model=server,
            work_prompt=prompt,
            client_skill=skill_path,
            question_record=questions_dir,
        )
        records = []
        started = time.monotonic()
        for question in questions:
            qid = question["question_id"]
            path = questions_dir / f"{qid}.json"
            previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
            if previous and previous.get("status") == "completed":
                if previous.get("skill_sha256") != skill_hashes[cid]:
                    raise ValueError(f"{path} 的 Skill 校验值不匹配")
                records.append(previous)
                print(f"{cid} {qid} 已完成，跳过", flush=True)
                continue
            usage = TokenUsage(**(previous or {}).get("token_usage", {}))
            attempts = int((previous or {}).get("attempts", 0))
            before_checks = model.checks
            try:
                result = solver(session, question, inputs.parent, math.inf)
                if result.question_id != qid:
                    raise ValueError("作答题号不匹配")
            except Exception as exc:
                if isinstance(exc, TimeoutError):
                    message = "规定时间内未完成"
                else:
                    message = str(exc) or type(exc).__name__
                result = SimpleNamespace(
                    question_id=qid,
                    is_correct=False,
                    trajectory=getattr(exc, "partial_content", "") or "",
                    feedback="",
                    execution_error="",
                    error=message,
                    grader_error="",
                    token_usage=getattr(exc, "token_usage", TokenUsage()),
                )
            usage.add(result.token_usage)
            attempts += 1
            failed = bool(result.error or result.grader_error)
            record = {
                "question_id": qid,
                "client_id": cid,
                "model": server["model"],
                "skill_sha256": skill_hashes[cid],
                "skill_prompt_verified": model.checks > before_checks,
                "status": "failed" if failed else "completed",
                "attempts": attempts,
                "is_correct": None if failed else bool(result.is_correct),
                "trajectory": result.trajectory,
                "feedback": result.feedback,
                "execution_error": result.execution_error,
                "error": result.error or result.grader_error,
                "token_usage": asdict(usage),
            }
            写json(path, record)
            records.append(record)
            print(f"{cid} {qid} {'完成' if not failed else '异常 ' + record['error']}", flush=True)

        total_usage = TokenUsage()
        for record in records:
            total_usage.add(TokenUsage(**record["token_usage"]))
        failed = [r["question_id"] for r in records if r["status"] != "completed"]
        correct = sum(r["is_correct"] is True for r in records)
        verified = sum(bool(r.get("skill_prompt_verified")) for r in records)
        summary = {
            "client_id": cid,
            "client_model": specs[cid]["model"],
            "server_model": server["model"],
            "status": "incomplete" if failed else "completed",
            "total_questions": len(records),
            "completed_questions": len(records) - len(failed),
            "correct_questions": correct,
            "accuracy": correct / len(records),
            "failed_questions": failed,
            "skill_sha256": skill_hashes[cid],
            "skill_prompt_verified_questions": verified,
            "elapsed_seconds": time.monotonic() - started,
            "token_usage": asdict(total_usage),
        }
        写json(folder / "summary.json", summary)
        overall[cid] = summary
        print(f"{cid} 完成，正确率 {summary['accuracy']:.2%}，异常 {len(failed)} 题", flush=True)

    baseline_path = BASELINE_DIR / "summary.json"
    reference_baseline_accuracy = json.loads(baseline_path.read_text(encoding="utf-8"))["accuracy"]
    for row in overall.values():
        row["baseline_accuracy"] = reference_baseline_accuracy
        row["skill_gain_percentage_points"] = (row["accuracy"] - reference_baseline_accuracy) * 100
    写json(
        output / "汇总.json",
        {
            "status": "completed" if all(r["status"] == "completed" for r in overall.values()) else "incomplete",
            "serial": True,
            "max_workers": 1,
            "one_skill_per_run": True,
            "baseline_accuracy": reference_baseline_accuracy,
            "baseline_comparable": True,
            "baseline_dir": str(BASELINE_DIR.relative_to(ROOT)),
            "baseline_note": "与今天上午无 Skill 基准使用相同题库、提示词、模型和请求参数，仅增加当前 Skill",
            "clients": overall,
        },
    )
    print(f"测评结束，结果目录：{output}", flush=True)
    if any(r["status"] != "completed" for r in overall.values()):
        raise RuntimeError("部分客户端存在异常题，请查看各端 summary.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--技能目录", required=True)
    parser.add_argument("--输出目录")
    parser.add_argument("--客户端", nargs="+")
    parser.add_argument("--题号")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    skills_dir = Path(args.技能目录)
    if not skills_dir.is_absolute():
        skills_dir = ROOT / skills_dir
    if not args.live:
        检查(skills_dir)
        return
    if args.输出目录:
        output = Path(args.输出目录)
        if not output.is_absolute():
            output = ROOT / output
    else:
        output = ROOT / "records/能力解耦验证_100题表格任务" / (
            "十份技能串行测评_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
    运行(skills_dir, output, args.客户端, args.题号)


if __name__ == "__main__":
    main()
