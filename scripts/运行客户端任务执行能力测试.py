"""十个客户端按编号串行完成 pre_test，只收集无 Skill 原始回答，不判分。

在项目根目录运行
    python -X utf8 scripts/运行客户端任务执行能力测试.py --check
    python -X utf8 scripts/运行客户端任务执行能力测试.py

同一目录自动续跑。要独立重做整卷，可用 --output 指定新的结果目录。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import httpx
import yaml
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "dataset/buyer/pre_test/inputs.jsonl"
OUTPUT = ROOT / "records/十客户端无技能综合测试_200题"
CLIENT_IDS = [f"client_{i}" for i in range(1, 11)]
BENCHMARKS = ("ifbench", "mmlu_pro", "livecodebench", "mmlu_formal_logic")
MAX_ATTEMPTS = 2  # 首次请求 + 最多一次超时重试


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        errors="backslashreplace",
    )
    tmp.replace(path)


def load_setup():
    raw = INPUTS.read_bytes()
    questions = [json.loads(line) for line in raw.decode("utf-8-sig").split("\n") if line.strip()]
    if Counter(q["benchmark"] for q in questions) != {name: 50 for name in BENCHMARKS}:
        raise ValueError("pre_test 应包含四类题，每类 50 道")
    for i, q in enumerate(questions, 1):
        if (
            q["question_id"] != f"buyer_pre_test_{i:04d}"
            or not isinstance(q.get("instruction"), str)
            or not q["instruction"].strip()
        ):
            raise ValueError(f"第 {i} 题的题号或题面异常")

    config = yaml.safe_load((ROOT / "configs/assessment.yaml").read_text(encoding="utf-8"))
    specs = yaml.safe_load((ROOT / config["clients"]).read_text(encoding="utf-8"))["clients"]
    env = dotenv_values(ROOT / ".env", interpolate=False)
    clients, keys = {}, {}
    for cid in CLIENT_IDS:
        spec = specs[cid]
        name = spec["api_key_env"]
        keys[cid] = os.environ.get(name) or env.get(name)
        if not keys[cid]:
            raise ValueError(f"{cid} 缺少环境变量 {name}，请检查项目 .env")
        clients[cid] = {"model": spec["model"], "base_url": spec["base_url"].rstrip("/")}

    # 只取接口与模型名。所有客户端和重试请求都使用同一组参数。
    manifest = {
        "inputs_sha256": hashlib.sha256(raw).hexdigest(),
        "clients": clients,
        "request_timeout": config["request_timeout"],
        "max_attempts": MAX_ATTEMPTS,
        "request": {
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "max_tokens": config["work_max_tokens"],
            "stream": False,
        },
    }
    return questions, manifest, keys


def token_count(value):
    """只记录接口实际报告的用量，缺失或异常时保留为 null。"""
    if isinstance(value, str) and value.isdecimal() and len(value) < 20:
        return int(value)
    return value if type(value) is int and value >= 0 else None


async def request_answer(http, body, timeout):
    # 单次请求有独立的总时限，避免分段返回让读超时不断重新计时。
    try:
        response = await asyncio.wait_for(http.post("chat/completions", json=body), timeout)
        if response.status_code in (408, 504, 522, 524):
            return {"status": "timeout", "error": f"HTTP {response.status_code}"}
        if response.status_code != 200:
            return {"status": "error", "error": f"HTTP {response.status_code}"}

        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]
        content = message.get("content")
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        reasoning = details.get("reasoning_tokens")
        if reasoning is None:
            reasoning = usage.get("reasoning_tokens")
        finish = choice.get("finish_reason")
        result = {
            "status": "completed",
            # IFBench 会检查空白字符，原文不能 strip()。编程题也只保存文本。
            "answer": content if isinstance(content, str) else "",
            "finish_reason": finish if isinstance(finish, str) else None,
            "token_usage": {
                "input_tokens": token_count(usage.get("prompt_tokens")),
                "output_tokens": token_count(usage.get("completion_tokens")),
                "reasoning_tokens": token_count(reasoning),
            },
        }
        result["thinking_detected"] = bool(
            result["token_usage"]["reasoning_tokens"]
            or message.get("reasoning_content")
            or message.get("reasoning")
            or message.get("reasoning_details")
        )
        if result["finish_reason"] == "length":
            result.update(status="error", error="输出被截断")
        elif result["finish_reason"] == "content_filter":
            result.update(status="error", error="内容被过滤")
        elif not result["answer"].strip():
            result.update(status="error", error="模型未返回正文")
        return result
    except (asyncio.TimeoutError, httpx.TimeoutException):
        return {"status": "timeout", "error": "模型请求超时"}
    except Exception as exc:
        # 仅记录异常类型，避免把认证信息或接口返回的敏感内容写入文件。
        return {"status": "error", "error": type(exc).__name__}


async def answer_question(http, cid, spec, question, manifest, path):
    qid = question["question_id"]
    record = {
        "client_id": cid,
        "model": spec["model"],
        "question_id": qid,
        "benchmark": question["benchmark"],
        "attempts": 0,
        "elapsed_seconds": 0.0,
        "answer": "",
        "token_usage": None,
        "error": "",
    }
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["status"] != "running":
            return record
        # 请求发出前就记下次数。中断后即使不知道服务端是否收到，也不会发第三次。
        if record["attempts"] >= MAX_ATTEMPTS:
            record.update(status="error", error="重试时运行中断，未保存完整响应")
            write_json(path, record)
            return record
        record["retry_reason"] = "上次请求中断"

    body = {
        **manifest["request"],
        "model": spec["model"],
        "messages": [{"role": "user", "content": question["instruction"]}],
    }
    for attempt in range(record["attempts"] + 1, MAX_ATTEMPTS + 1):
        record.update(status="running", attempts=attempt, retries=attempt - 1)
        write_json(path, record)
        started = time.monotonic()
        result = await request_answer(http, body, manifest["request_timeout"])
        record["elapsed_seconds"] = round(record["elapsed_seconds"] + time.monotonic() - started, 3)
        if result["status"] == "timeout" and attempt < MAX_ATTEMPTS:
            record["retry_reason"] = result["error"]
            print(f"  {cid} {qid} 超时，重试 1/1", flush=True)
            continue
        record.update(result)
        write_json(path, record)
        return record


async def run(output, questions, manifest, keys):
    summaries = {}
    for cid, spec in manifest["clients"].items():
        print(f"\n{cid}  {spec['model']}", flush=True)
        counts = Counter()
        async with httpx.AsyncClient(
            base_url=spec["base_url"] + "/",
            headers={"Authorization": f"Bearer {keys[cid]}"},
            timeout=manifest["request_timeout"],
            trust_env=False,
        ) as http:
            for i, question in enumerate(questions, 1):
                qid = question["question_id"]
                path = output / cid / f"{qid}.json"
                row = await answer_question(http, cid, spec, question, manifest, path)
                counts[row["status"]] += 1
                counts["retries"] += row["retries"]
                warning = ""
                if row.get("thinking_detected"):
                    counts["thinking_detected"] += 1
                    warning = "  警告：接口仍返回思考信号"
                print(
                    f"  {i:3d}/{len(questions)} {qid} {row['status']} "
                    f"{row['elapsed_seconds']:.2f}s {row['error']}{warning}",
                    flush=True,
                )

        summaries[cid] = {
            "model": spec["model"],
            "total": len(questions),
            **{
                k: counts[k]
                for k in ("completed", "timeout", "error", "retries", "thinking_detected")
            },
        }
        write_json(output / cid / "summary.json", summaries[cid])
        write_json(output / "汇总.json", summaries)
        print(
            f"{cid} 已作答 {counts['completed']}，超时 {counts['timeout']}，"
            f"异常 {counts['error']}，重试 {counts['retries']}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="只检查题目、配置和续跑条件，不联网、不写文件"
    )
    parser.add_argument("--output", type=Path, default=OUTPUT, help="结果目录，默认相对项目根目录")
    args = parser.parse_args()
    questions, manifest, keys = load_setup()
    output = (ROOT / args.output).resolve()
    run_file = output / "run.json"
    if run_file.is_file():
        if json.loads(run_file.read_text(encoding="utf-8")) != manifest:
            raise ValueError("题卷、模型或作答设置与已有记录不同，请用 --output 指定新目录")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("结果目录已有文件且缺少 run.json，请用 --output 指定新目录")

    print(f"{len(keys)} 个客户端串行，每端 {len(questions)} 题，无 Skill，关闭思考，温度 0")
    print(
        f"每次限时 {manifest['request_timeout']} 秒，超时重试 1 次，"
        f"输出上限 {manifest['request']['max_tokens']} token"
    )
    print(f"结果目录 {output}")
    if args.check:
        print("离线检查通过，未请求模型，未创建实验记录。")
        return
    if not run_file.exists():
        write_json(run_file, manifest)
    asyncio.run(run(output, questions, manifest, keys))


if __name__ == "__main__":
    main()
