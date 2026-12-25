"""能力解耦实验。只调用主流程现有模块，不修改 src。

三个 stage：
1. 客户端无 Skill 做 100 道验证题
2. 客户端用 20 道训练题生成 Skill
3. step-5 用同一套验证题测评空白基准和 10 份 Skill
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values
from src.common.skill_tokens import SKILL_ENCODING, skill_token_record
from src.client.assessment.grader import SpreadsheetGrader
from src.client.assessment.model import ChatModel, ModelError
from src.client.assessment.runner import TokenUsage, load_questions
from src.client.assessment.solver import SpreadsheetSolver
from src.client.assessment.work import (
    MAX_ATTEMPTS as WORK_MAX_ATTEMPTS,
    MAX_NESTING as WORK_MAX_NESTING,
    MAX_TOKENS as WORK_MAX_TOKENS,
    QUESTION_SECONDS as WORK_QUESTION_SECONDS,
    REQUEST_SECONDS as WORK_REQUEST_SECONDS,
)

MAX_WORKERS = 3
# 客户端做题采用内层实际限制，反思仍单独保留较大输出空间。
CLIENT_WORK_MAX_TOKENS = WORK_MAX_TOKENS
CLIENT_REFLECT_MAX_TOKENS = 16384
# step-5 会先输出一段思考内容。4096 不够，服务器测评单独放宽到 8192。
SERVER_WORK_MAX_TOKENS = 8192
SQL_FIELDS = {"sql", "db_id", "question", "evidence"}
SQL_PATTERN = re.compile(
    r"(?i)\b(SQL|MySQL|PostgreSQL|SQLite|T-SQL|PLSQL|数据库|DATABASE)\b"
    r"|\bSELECT\b[\s\S]{0,200}\bFROM\b"
    r"|\bINSERT\s+INTO\b|\bDELETE\s+FROM\b|\bCREATE\s+TABLE\b"
)


def 读配置(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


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


def 取环境变量(name: str, env: dict) -> str:
    value = os.environ.get(name) or env.get(name)
    if not value:
        raise ValueError(f"未配置环境变量 {name}")
    return value


class 退避重试模型:
    """每题最多三次调用，总耗时不超过规定时间。只重试限流、五xx和超时。"""

    def __init__(
        self,
        api_key: str,
        timeout: float,
        max_attempts: int = 3,
        time_budget: float = 180.0,
    ):
        self.inner = ChatModel(api_key, timeout)
        self.max_attempts = max_attempts
        self.time_budget = time_budget

    @staticmethod
    def 可重试(exc: Exception) -> bool:
        if isinstance(exc, TimeoutError):
            return True
        text = str(exc)
        if "HTTP 429" in text:
            return True
        return bool(re.search(r"HTTP 5\d\d", text))

    def chat(self, client, messages, max_tokens, remaining):
        started = time.monotonic()
        deadline = started + min(self.time_budget, remaining)
        retry_usage = TokenUsage()
        for attempt in range(self.max_attempts):
            left = deadline - time.monotonic()
            if left <= 0:
                raise ModelError("规定时间内未完成", retry_usage)
            try:
                response = self.inner.chat(
                    client,
                    messages,
                    max_tokens,
                    min(remaining, left),
                )
                if retry_usage.call_count:
                    response.token_usage.add(retry_usage)
                return response
            except Exception as exc:
                retry_usage.add(getattr(exc, "token_usage", None) or TokenUsage())
                if not self.可重试(exc) or attempt >= self.max_attempts - 1:
                    raise
                delay = min(20.0, 5.0 * (2 ** attempt)) + random.uniform(0.0, 0.5)
                if time.monotonic() + delay >= deadline:
                    raise ModelError("规定时间内未完成", retry_usage) from exc
                print(
                    f"遇到可重试错误，第 {attempt + 1} 次退避 {delay:.1f} 秒：{exc}",
                    flush=True,
                )
                time.sleep(delay)
        raise ModelError("尝试次数已用尽，已记录异常", retry_usage)


def 建模型(spec: dict, timeout: float, env: dict) -> 退避重试模型:
    key = 取环境变量(spec["api_key_env"], env)
    return 退避重试模型(key, timeout)


def 模型配置(spec: dict) -> dict:
    return {
        k: v
        for k, v in spec.items()
        if not k.endswith("_data_path") and k not in ("cost_params", "exec_score")
    }


def 检查资料() -> dict:
    config = 读配置(ROOT / "configs/assessment.yaml")
    specs = 读配置(ROOT / config["clients"])["clients"]
    server = 读配置(ROOT / config["server_assessment"]["server"])["server"]
    if len(specs) != 10:
        raise ValueError(f"客户端应为 10 个，当前为 {len(specs)} 个")
    if server.get("model") != "step-5":
        raise ValueError(f"服务器模型应为 step-5，当前为 {server.get('model')}")

    train_path = ROOT / "dataset/buyer/reflection/inputs.jsonl"
    valid_path = ROOT / config["server_assessment"]["inputs"]
    train = load_questions(train_path)
    valid = load_questions(valid_path, expected=100)
    for name, rows in (("训练题", train), ("验证题", valid)):
        for row in rows:
            if SQL_FIELDS & set(k.lower() for k in row):
                raise ValueError(f"{name} {row['question_id']} 含有 SQL 字段")
            if SQL_PATTERN.search(row.get("instruction", "")):
                raise ValueError(f"{name} {row['question_id']} 疑似 SQL 题")
            workbook = (valid_path.parent if name == "验证题" else train_path.parent) / row["init_xlsx"]
            if not workbook.is_file():
                raise ValueError(f"{name} {row['question_id']} 缺少初始工作簿")

    env = dotenv_values(ROOT / ".env", interpolate=False)
    for cid, spec in specs.items():
        取环境变量(spec["api_key_env"], env)
    取环境变量(server["api_key_env"], env)
    if not (shutil.which("soffice") or shutil.which("soffice.com")):
        raise ValueError("未找到 LibreOffice，无法重算 Excel 公式")

    return {
        "config": config,
        "specs": specs,
        "server": server,
        "train": train,
        "valid": valid,
        "train_path": train_path,
        "valid_path": valid_path,
        "env": env,
    }


def 新实验目录(given: str | None, prefix: str = "") -> Path:
    if given:
        path = Path(given)
        if not path.is_absolute():
            path = ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = ROOT / "records/能力解耦验证_100题表格任务" / f"{prefix}{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def 写清单(path: Path, manifest: dict) -> None:
    old_path = path / "run.json"
    if old_path.is_file():
        old = json.loads(old_path.read_text(encoding="utf-8"))
        if old.get("settings_history"):
            manifest["settings_history"] = old["settings_history"]
        if old != manifest:
            old_settings = old.get("settings", {})
            new_settings = manifest.get("settings", {})
            upgraded = {**old, "settings": new_settings}
            if (
                upgraded != manifest
                or new_settings.get("work_max_tokens", 0)
                <= old_settings.get("work_max_tokens", 0)
            ):
                raise ValueError(f"实验输入与已有记录不一致：{old_path}")
            # 只允许放宽输出上限。已完成题目保留原记录，失败题目用新上限补跑。
            history = old.get("settings_history", []) + [old_settings]
            manifest["settings_history"] = history
            old["settings"] = new_settings
            old["settings_history"] = history
            写json(old_path, old)
    else:
        写json(old_path, manifest)


def 记录单题(path: Path, record: dict) -> None:
    写json(path, record)


def 无技能客户端测评(资料: dict, output: Path, client_ids=None, limit=None) -> None:
    config, specs = 资料["config"], 资料["specs"]
    work_max_tokens = max(config["work_max_tokens"], CLIENT_WORK_MAX_TOKENS)
    chosen = list(client_ids or specs)
    if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(specs):
        raise ValueError("客户端列表为空、重复或未配置")
    questions = 资料["valid"][:limit] if limit else 资料["valid"]
    inputs = 资料["valid_path"]
    answers = ROOT / config["server_assessment"]["answers"]
    grader = SpreadsheetGrader(answers)
    for question in questions:
        grader.check_question(question)

    output.mkdir(parents=True, exist_ok=True)
    prompt = ROOT / config["server_assessment"]["work_prompt"]
    manifest = {
        "version": 2,
        "stage": "客户端无技能测评",
        "prompt_sha256": 文件摘要(prompt),
        "clients": {cid: 模型配置(specs[cid]) for cid in chosen},
        "question_ids": [q["question_id"] for q in questions],
        "inputs_sha256": 文件摘要(inputs),
        "answers_sha256": 文件摘要(answers),
        "settings": {
            k: config[k]
            for k in ("work_max_tokens", "preview_chars", "calc_timeout", "request_timeout")
        },
        "retry_policy": {
            "max_attempts_per_question": 3,
            "time_budget_seconds_per_question": 360,
            "retry_on": ["timeout", "http_429", "http_5xx"],
            "retry_on_truncation": False,
        },
        "max_workers": MAX_WORKERS,
    }
    manifest["settings"]["work_max_tokens"] = work_max_tokens
    写清单(output, manifest)

    def work(cid: str) -> dict:
        client_dir = output / cid
        client_dir.mkdir(parents=True, exist_ok=True)
        blank = client_dir / "空白技能.md"
        if not blank.exists():
            blank.write_text("", encoding="utf-8")
        spec = specs[cid]
        model = 建模型(spec, config["request_timeout"], 资料["env"])
        solver = SpreadsheetSolver(
            model,
            grader,
            work_max_tokens,
            config["preview_chars"],
            config["calc_timeout"],
        )
        session = SimpleNamespace(
            client_model=模型配置(spec),
            work_prompt=prompt,
            client_skill=blank,
            question_record=client_dir,
        )
        usage = TokenUsage()
        rows = []
        started = time.monotonic()
        for question in questions:
            qid = question["question_id"]
            path = client_dir / f"{qid}.json"
            previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
            if previous and previous.get("status") == "completed":
                rows.append(previous)
                usage.add(TokenUsage(**previous["token_usage"]))
                continue
            question_usage = TokenUsage(**(previous or {}).get("token_usage", {}))
            attempts = int((previous or {}).get("attempts", 0)) + 1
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
            question_usage.add(result.token_usage)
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
                "client_id": cid,
                "model": spec["model"],
                "status": "failed" if failed else "completed",
                "attempts": attempts,
                "is_correct": None if failed else bool(result.is_correct),
                "trajectory": result.trajectory,
                "feedback": result.feedback,
                "execution_error": result.execution_error,
                "error": error_text,
                "异常类型": anomaly_type,
                "token_usage": asdict(question_usage),
            }
            记录单题(path, record)
            usage.add(question_usage)
            rows.append(record)
            print(f"{cid} {qid} {'完成' if not failed else '异常 ' + anomaly_type}", flush=True)
        failed = [r["question_id"] for r in rows if r["status"] != "completed"]
        anomalies = [
            {
                "question_id": r["question_id"],
                "异常类型": r.get("异常类型", "unknown"),
                "error": r.get("error", ""),
                "attempts": r.get("attempts", 0),
                "token_usage": r.get("token_usage", {}),
            }
            for r in rows
            if r["status"] != "completed"
        ]
        if anomalies:
            写json(client_dir / "异常题目.json", anomalies)
        summary = {
            "client_id": cid,
            "model": spec["model"],
            "status": "incomplete" if failed else "completed",
            "completed_questions": len(rows) - len(failed),
            "total_questions": len(rows),
            "correct_questions": sum(r["is_correct"] is True for r in rows),
            "accuracy": sum(r["is_correct"] is True for r in rows) / len(rows),
            "failed_questions": failed,
            "anomalies": anomalies,
            "elapsed_seconds": time.monotonic() - started,
            "token_usage": asdict(usage),
        }
        写json(client_dir / "summary.json", summary)
        return summary

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(chosen))) as pool:
        results = list(pool.map(work, chosen))
    for result in results:
        print(
            f"{result['client_id']} 无技能正确率 {result['accuracy']:.2%}，"
            f"状态 {result['status']}",
            flush=True,
        )
    all_anomalies = [
        {"client_id": result["client_id"], **anomaly}
        for result in results
        for anomaly in result.get("anomalies", [])
    ]
    if all_anomalies:
        写json(output / "异常题目.json", all_anomalies)
    if any(r["status"] != "completed" for r in results):
        raise RuntimeError("客户端无技能测评存在未完成题目，已写入异常题目.json")


def 找已完成技能(stage_dir: Path, cid: str, model: str) -> Path | None:
    root = stage_dir / "skills/assessment_skills"
    candidates = []
    if root.is_dir():
        for attempt in root.iterdir():
            folder = attempt / cid
            info_path = folder / "token_usage.json"
            skill_path = folder / "skill.md"
            if not info_path.is_file() or not skill_path.is_file():
                continue
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if (
                info.get("status") == "completed"
                and info.get("is_example") is False
                and info.get("model") == model
            ):
                candidates.append((attempt.name, folder))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def 生成客户端技能(资料: dict, stage_dir: Path, client_ids=None) -> Path:
    import src.client.assessment.__main__ as assessment_main

    config = dict(资料["config"])
    config["max_workers"] = MAX_WORKERS
    config["work_max_tokens"] = min(config["work_max_tokens"], CLIENT_WORK_MAX_TOKENS)
    config["reflect_max_tokens"] = max(config["reflect_max_tokens"], CLIENT_REFLECT_MAX_TOKENS)
    config["question_time_limit"] = min(
        config.get("question_time_limit") or WORK_QUESTION_SECONDS,
        WORK_QUESTION_SECONDS,
    )
    all_specs = 资料["specs"]
    chosen = list(client_ids or all_specs)
    if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(all_specs):
        raise ValueError("客户端列表为空、重复或未配置")
    specs = {cid: all_specs[cid] for cid in chosen}
    stage_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 3,
        "stage": "客户端技能生成",
        "clients": {cid: 模型配置(spec) for cid, spec in specs.items()},
        "prompts": {
            "work.md": 文件摘要(ROOT / config["server_assessment"]["work_prompt"]),
            "reflect.md": 文件摘要(ROOT / "prompts/client/assessment/reflect.md"),
        },
        "train_sha256": 文件摘要(资料["train_path"]),
        "answers_sha256": 文件摘要(ROOT / config["answers"]),
        "settings": {
            "work_max_tokens": config["work_max_tokens"],
            "work_max_attempts": WORK_MAX_ATTEMPTS,
            "work_max_tokens_per_question": config["work_max_tokens"] * WORK_MAX_ATTEMPTS,
            "work_request_timeout": min(WORK_REQUEST_SECONDS, config["request_timeout"]),
            "work_max_function_nesting": WORK_MAX_NESTING,
            "work_stream": True,
            "reflect_max_tokens": config["reflect_max_tokens"],
            "skill_content_checks": False,
            "skill_save_mode": "模型输出原样保存各版本",
            "request_timeout": config["request_timeout"],
            "question_time_limit": config.get("question_time_limit"),
        },
        "retry_policy": {
            "max_attempts_per_question": WORK_MAX_ATTEMPTS,
            "time_budget_seconds_per_question": config.get("question_time_limit"),
            "retry_on": [
                "repetition",
                "truncated",
                "invalid_json",
                "invalid_edit",
                "timeout",
                "http_429",
                "http_5xx",
                "transport",
            ],
            "retry_on_truncation": True,
            "on_question_failure": "内容错误或传输错误最多纠错一次，普通答错不重试，失败题继续纳入反思",
        },
        "max_workers": MAX_WORKERS,
    }
    写清单(stage_dir, manifest)

    missing = [
        cid for cid, spec in specs.items() if 找已完成技能(stage_dir, cid, spec["model"]) is None
    ]
    if missing:
        print(f"需要生成 Skill 的客户端：{missing}", flush=True)
        with patch.object(
            assessment_main,
            "ChatModel",
            lambda key, timeout: 退避重试模型(
                key, timeout, time_budget=config["question_time_limit"]
            ),
        ):
            results = assessment_main.run(
                config,
                stage_dir,
                client_ids=missing,
                live=True,
            )
        if any(not result.completed for result in results):
            raise RuntimeError("有客户端未完成 Skill 生成，请查看记录后重跑")

    final = stage_dir / "最终技能"
    final.mkdir(parents=True, exist_ok=True)
    for cid, spec in specs.items():
        source = 找已完成技能(stage_dir, cid, spec["model"])
        if source is None:
            raise RuntimeError(f"{cid} 没有已完成 Skill")
        skill_text = (source / "skill.md").read_text(encoding="utf-8")
        measurement = skill_token_record(skill_text)
        target = final / cid
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "skill.md", target / "skill.md")
        shutil.copy2(source / "token_usage.json", target / "token_usage.json")
        写json(
            target / "技能token数.json",
            {
                "client_id": cid, "tokens": measurement["skill_tokens"],
                "encoding": SKILL_ENCODING, "limit_enforced": False, **measurement,
            },
        )
    print(f"最终 Skill 目录：{final}", flush=True)
    return final


def 服务器技能测评(资料: dict, stage_dir: Path, skills_dir: Path) -> Path:
    import src.server.assessment.runner as server_runner

    config = dict(资料["config"])
    config["work_max_tokens"] = max(config["work_max_tokens"], SERVER_WORK_MAX_TOKENS)
    config["server_assessment"] = dict(config["server_assessment"])
    config["server_assessment"]["max_workers"] = MAX_WORKERS
    config["server_assessment"]["max_retries"] = 2
    stage_dir.mkdir(parents=True, exist_ok=True)

    def resilient_model(spec, timeout, live):
        if not live:
            return server_runner.OfflineModel()
        return 建模型(spec, timeout, 资料["env"])

    with patch.object(server_runner, "_model", resilient_model):
        result_dir = server_runner.run_assessment(
            config,
            skills_dir,
            stage_dir,
            live=True,
        )
    shutil.copy2(result_dir / "scores.json", stage_dir / "scores.json")
    (stage_dir / "结果路径.txt").write_text(str(result_dir) + "\n", encoding="utf-8")
    print(f"服务器测评结果：{result_dir / 'scores.json'}", flush=True)
    return result_dir


def 单题服务器冒烟(资料: dict, output: Path) -> None:
    config, server = 资料["config"], 资料["server"]
    work_max_tokens = max(config["work_max_tokens"], SERVER_WORK_MAX_TOKENS)
    question = 资料["valid"][0]
    inputs = 资料["valid_path"]
    grader = SpreadsheetGrader(ROOT / config["server_assessment"]["answers"])
    grader.check_question(question)
    output.mkdir(parents=True, exist_ok=True)
    blank = output / "空白技能.md"
    blank.write_text("", encoding="utf-8")
    model = 建模型(server, config["request_timeout"], 资料["env"])
    solver = SpreadsheetSolver(
        model,
        grader,
        work_max_tokens,
        config["preview_chars"],
        config["calc_timeout"],
    )
    session = SimpleNamespace(
        client_model=server,
        work_prompt=ROOT / config["server_assessment"]["work_prompt"],
        client_skill=blank,
        question_record=output,
    )
    started = time.monotonic()
    result = solver(session, question, inputs.parent, math.inf)
    record = {
        "question_id": question["question_id"],
        "model": server["model"],
        "status": "failed" if result.error or result.grader_error else "completed",
        "is_correct": None if result.error or result.grader_error else bool(result.is_correct),
        "error": result.error or result.grader_error,
        "feedback": result.feedback,
        "token_usage": asdict(result.token_usage),
        "elapsed_seconds": time.monotonic() - started,
    }
    写json(output / "summary.json", record)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
    if record["status"] != "completed":
        raise RuntimeError("服务器单题冒烟失败")


def 本地检查(资料: dict) -> None:
    print("检查通过")
    print(f"客户端数量：{len(资料['specs'])}")
    print(f"训练题数量：{len(资料['train'])}，全部为电子表格题")
    print(f"验证题数量：{len(资料['valid'])}，全部为电子表格题")
    print(f"服务器模型：{资料['server']['model']}")
    print(f"并发上限：{MAX_WORKERS}")
    raw_limit = 资料["config"].get("question_time_limit")
    effective_limit = min(raw_limit or WORK_QUESTION_SECONDS, WORK_QUESTION_SECONDS)
    print(f"客户端单题总时限：{effective_limit} 秒")
    print("预计正式调用：2340 次，不含重试")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("检查", "冒烟", "客户端无技能测评", "生成技能", "服务器测评", "全量"):
        p = sub.add_parser(name)
        p.add_argument("--实验目录")
        p.add_argument("--客户端", nargs="+")
        if name in {"冒烟", "客户端无技能测评", "生成技能", "服务器测评", "全量"}:
            p.add_argument("--live", action="store_true", help="显式允许真实模型调用")
    args = parser.parse_args()

    if args.command == "检查":
        本地检查(检查资料())
        return

    if not args.live:
        parser.error("真实实验必须显式加上 --live，避免误产生费用")

    资料 = 检查资料()
    prefix = "冒烟_" if args.command == "冒烟" else ""
    experiment_dir = 新实验目录(args.实验目录, prefix=prefix)

    if args.command == "冒烟":
        chosen = args.客户端 or list(资料["specs"])[:MAX_WORKERS]
        无技能客户端测评(资料, experiment_dir / "客户端无技能", client_ids=chosen, limit=1)
        单题服务器冒烟(资料, experiment_dir / "服务器基准")
        print(f"冒烟产物：{experiment_dir}", flush=True)
    elif args.command == "客户端无技能测评":
        无技能客户端测评(资料, experiment_dir / "01_客户端无技能测评", client_ids=args.客户端)
    elif args.command == "生成技能":
        生成客户端技能(
            资料, experiment_dir / "02_客户端技能生成", client_ids=args.客户端
        )
    elif args.command == "服务器测评":
        skills = experiment_dir / "02_客户端技能生成/最终技能"
        if not skills.is_dir():
            raise ValueError("请先运行生成技能阶段")
        服务器技能测评(资料, experiment_dir / "03_服务器技能测评", skills)
    elif args.command == "全量":
        无技能客户端测评(资料, experiment_dir / "01_客户端无技能测评")
        skills = 生成客户端技能(资料, experiment_dir / "02_客户端技能生成")
        服务器技能测评(资料, experiment_dir / "03_服务器技能测评", skills)
        print(f"实验完成：{experiment_dir}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
