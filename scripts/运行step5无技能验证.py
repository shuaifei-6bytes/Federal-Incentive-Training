"""让 step-5 无 Skill 做 100 道电子表格验证题，并保存全部产物。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values
from src.client.assessment.grader import SpreadsheetGrader
from src.client.assessment.model import ChatModel, ModelError
from src.client.assessment.runner import TokenUsage, load_questions
from src.client.assessment.solver import SpreadsheetSolver

MAX_WORKERS = 3
WORK_MAX_TOKENS = 8192
HARD_WORK_MAX_TOKENS = 16384
MAX_ATTEMPTS = 3
TIME_BUDGET_SECONDS = 360


def 写json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def 文件摘要(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Step5模型:
    """每题最多三次调用、六分钟。截断只提高一次上限，仍失败就记录异常。"""

    def __init__(
        self,
        api_key: str,
        timeout: float,
        max_attempts: int = MAX_ATTEMPTS,
        time_budget: float = TIME_BUDGET_SECONDS,
    ):
        self.inner = ChatModel(api_key, timeout)
        self.max_attempts = max_attempts
        self.time_budget = time_budget

    @staticmethod
    def 可重试(exc: Exception) -> bool:
        text = str(exc)
        return isinstance(exc, TimeoutError) or "HTTP 429" in text or bool(
            re.search(r"HTTP 5\d\d", text)
        )

    def chat(self, client, messages, max_tokens, remaining):
        started = time.monotonic()
        deadline = started + self.time_budget
        retry_usage = TokenUsage()
        current_limit = max_tokens
        for attempt in range(self.max_attempts):
            left = deadline - time.monotonic()
            if left <= 0:
                raise ModelError("题目总耗时超过六分钟，已记录异常", retry_usage)
            try:
                response = self.inner.chat(
                    client,
                    messages,
                    current_limit,
                    min(remaining, left),
                )
                if retry_usage.call_count:
                    response.token_usage.add(retry_usage)
                return response
            except Exception as exc:
                retry_usage.add(getattr(exc, "token_usage", None) or TokenUsage())
                text = str(exc)
                if "模型输出被截断" in text:
                    if current_limit < HARD_WORK_MAX_TOKENS:
                        current_limit = HARD_WORK_MAX_TOKENS
                        print(
                            f"step-5 输出截断，上限提高到 {HARD_WORK_MAX_TOKENS}",
                            flush=True,
                        )
                        continue
                    raise ModelError("模型输出连续截断，已记录异常", retry_usage) from exc
                if not self.可重试(exc) or attempt >= self.max_attempts - 1:
                    raise
                delay = min(20.0, 5.0 * (2 ** attempt)) + random.uniform(0.0, 0.5)
                if time.monotonic() + delay >= deadline:
                    raise ModelError("题目总耗时超过六分钟，已记录异常", retry_usage) from exc
                print(
                    f"step-5 第 {attempt + 1} 次退避 {delay:.1f} 秒：{exc}",
                    flush=True,
                )
                time.sleep(delay)
        raise ModelError("step-5 尝试次数已用尽，已记录异常", retry_usage)


def 读取配置() -> dict:
    config = yaml.safe_load((ROOT / "configs/assessment.yaml").read_text(encoding="utf-8"))
    server = yaml.safe_load(
        (ROOT / config["server_assessment"]["server"]).read_text(encoding="utf-8")
    )["server"]
    if server.get("model") != "step-5":
        raise ValueError(f"服务器模型不是 step-5：{server.get('model')}")
    # 统一使用低推理强度，不发送关闭思考参数。
    server = {**server, "extra_body": {"reasoning_effort": "low"}}
    inputs = ROOT / config["server_assessment"]["inputs"]
    answers = ROOT / config["server_assessment"]["answers"]
    questions = load_questions(inputs, expected=100)
    for row in questions:
        if {"sql", "db_id", "question", "evidence"} & set(k.lower() for k in row):
            raise ValueError(f"{row['question_id']} 含有 SQL 字段")
        if not str(row["init_xlsx"]).endswith(".xlsx"):
            raise ValueError(f"{row['question_id']} 不是电子表格题")
    return config, server, inputs, answers, questions


def 检查() -> None:
    config, server, inputs, answers, questions = 读取配置()
    env = dotenv_values(ROOT / ".env", interpolate=False)
    if not (os.environ.get(server["api_key_env"]) or env.get(server["api_key_env"])):
        raise ValueError(f"未配置 {server['api_key_env']}")
    print("检查通过")
    print("模型：step-5")
    print("题库：dataset/buyer/validation/inputs.jsonl")
    print("题量：100 道电子表格题")
    print("并发：3")
    print("温度：0")
    print("推理强度：", server.get("extra_body", {}).get("reasoning_effort", "默认"))


def 运行(output: Path, only_question: str | None = None) -> None:
    config, server, inputs, answers, questions = 读取配置()
    if only_question:
        questions = [q for q in questions if q["question_id"] == only_question]
        if len(questions) != 1:
            raise ValueError(f"未找到唯一题目 {only_question}")
    env = dotenv_values(ROOT / ".env", interpolate=False)
    key = os.environ.get(server["api_key_env"]) or env.get(server["api_key_env"])
    if not key:
        raise ValueError(f"未配置 {server['api_key_env']}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 2,
        "model": server,
        "temperature": server.get("temperature", 0),
        "work_max_tokens": WORK_MAX_TOKENS,
        "hard_work_max_tokens": HARD_WORK_MAX_TOKENS,
        "max_attempts_per_question": MAX_ATTEMPTS,
        "time_budget_seconds_per_question": TIME_BUDGET_SECONDS,
        "max_workers": MAX_WORKERS,
        "inputs": str(inputs.relative_to(ROOT)),
        "inputs_sha256": 文件摘要(inputs),
        "answers": str(answers.relative_to(ROOT)),
        "answers_sha256": 文件摘要(answers),
        "question_ids": [q["question_id"] for q in questions],
        "prompt": str((ROOT / config["server_assessment"]["work_prompt"]).relative_to(ROOT)),
        "prompt_sha256": 文件摘要(ROOT / config["server_assessment"]["work_prompt"]),
    }
    manifest_path = output / "run.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old != manifest:
            raise ValueError("实验输入与已有记录不一致，请换一个输出目录")
    else:
        写json(manifest_path, manifest)

    grader = SpreadsheetGrader(answers)
    for question in questions:
        grader.check_question(question)
    blank = output / "空白技能.md"
    if not blank.exists():
        blank.write_text("", encoding="utf-8")
    model = Step5模型(key, config["request_timeout"])
    solver = SpreadsheetSolver(
        model,
        grader,
        WORK_MAX_TOKENS,
        config["preview_chars"],
        config["calc_timeout"],
    )
    prompt = ROOT / config["server_assessment"]["work_prompt"]
    session = SimpleNamespace(
        client_model=server,
        work_prompt=prompt,
        client_skill=blank,
        question_record=output,
    )
    started = time.monotonic()

    def work(question: dict) -> dict:
        qid = question["question_id"]
        path = output / "questions" / f"{qid}.json"
        previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if previous and previous.get("status") == "completed":
            print(f"{qid} 已完成，跳过", flush=True)
            return previous
        usage = TokenUsage(**(previous or {}).get("token_usage", {}))
        attempts = int((previous or {}).get("attempts", 0))
        attempts += 1
        try:
            result = solver(session, question, inputs.parent, math.inf)
            if result.question_id != qid:
                raise ValueError("作答题号不匹配")
        except Exception as exc:
            result = SimpleNamespace(
                question_id=qid,
                is_correct=False,
                trajectory="",
                feedback="",
                execution_error="",
                error=str(exc) or type(exc).__name__,
                grader_error="",
                token_usage=getattr(exc, "token_usage", TokenUsage()),
            )
        usage.add(result.token_usage)
        failed = bool(result.error or result.grader_error)
        error_text = result.error or result.grader_error
        if not failed:
            anomaly_type = ""
        elif "截断" in error_text:
            anomaly_type = "output_truncated"
        elif "超时" in error_text or "耗时" in error_text:
            anomaly_type = "timeout"
        elif "HTTP 429" in error_text:
            anomaly_type = "rate_limit"
        elif "HTTP 5" in error_text:
            anomaly_type = "server_error"
        elif result.grader_error:
            anomaly_type = "grader_error"
        else:
            anomaly_type = "model_error"
        record = {
            "question_id": qid,
            "model": server["model"],
            "status": "failed" if failed else "completed",
            "attempts": attempts,
            "is_correct": None if failed else bool(result.is_correct),
            "trajectory": result.trajectory,
            "feedback": result.feedback,
            "execution_error": result.execution_error,
            "error": error_text,
            "异常类型": anomaly_type,
            "token_usage": asdict(usage),
        }
        写json(path, record)
        print(f"{qid} {'完成' if not failed else '异常 ' + anomaly_type}", flush=True)
        return record

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        records = list(pool.map(work, questions))

    total_usage = TokenUsage()
    for record in records:
        total_usage.add(TokenUsage(**record["token_usage"]))
    failed = [r["question_id"] for r in records if r["status"] != "completed"]
    anomalies = [
        {
            "question_id": r["question_id"],
            "异常类型": r.get("异常类型", "unknown"),
            "error": r.get("error", ""),
            "attempts": r.get("attempts", 0),
            "token_usage": r.get("token_usage", {}),
        }
        for r in records
        if r["status"] != "completed"
    ]
    if anomalies:
        写json(output / "异常题目.json", anomalies)
    correct = sum(r["is_correct"] is True for r in records)
    summary = {
        "model": server["model"],
        "temperature": server.get("temperature", 0),
        "status": "incomplete" if failed else "completed",
        "total_questions": len(records),
        "completed_questions": len(records) - len(failed),
        "correct_questions": correct,
        "accuracy": correct / len(records),
        "failed_questions": failed,
        "anomalies": anomalies,
        "elapsed_seconds": time.monotonic() - started,
        "token_usage": asdict(total_usage),
    }
    写json(output / "summary.json", summary)
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question_id", "status", "is_correct", "attempts", "异常类型", "error"])
        for record in records:
            writer.writerow(
                [
                    record["question_id"],
                    record["status"],
                    record["is_correct"],
                    record["attempts"],
                    record.get("异常类型", ""),
                    record["error"],
                ]
            )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if failed:
        raise RuntimeError(f"还有 {len(failed)} 题未完成，已写入异常题目.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--输出目录")
    parser.add_argument("--题号", help="只跑指定题目，例如 buyer_validation_0004")
    parser.add_argument("--live", action="store_true", help="显式允许真实模型调用")
    args = parser.parse_args()
    if args.live:
        _, server, _, _, _ = 读取配置()
        effort = server["extra_body"]["reasoning_effort"]
        mode = "低推理强度" if effort == "low" else f"推理强度{effort}"
        output = Path(args.输出目录) if args.输出目录 else ROOT / "records/能力解耦验证_100题表格任务" / (
            f"step5无技能验证_{mode}_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        if not output.is_absolute():
            output = ROOT / output
        运行(output, args.题号)
        print(f"产物目录：{output}", flush=True)
    else:
        检查()


if __name__ == "__main__":
    main()
