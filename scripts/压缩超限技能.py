# -*- coding: utf-8 -*-
"""压缩数据量敏感性实验中超过 2000 token 的最终 Skill。

默认只检查，不调用模型、不写结果。加 --live 才正式压缩。
压缩结果另存为 v5_压缩后.md，原始 v5.md 不覆盖。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.client.assessment.runner import TokenUsage
from src.common.skill_tokens import (
    SKILL_ENCODING,
    SKILL_MAX_TOKENS,
    SKILL_TOKEN_BASIS,
    count_skill_tokens,
    normalize_skill,
    skill_token_record,
)

DEFAULT_ROOT = ROOT / "records/数据量敏感性实验/client_1-client_4-client_6_seed42"
TARGET_TOKENS = 1700
MIN_TOKENS = 1500
MAX_TOKENS = 2100
MAX_ATTEMPTS = 2
OUTPUT_LIMIT = 8192


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def compression_prompt(original_tokens: int, attempt: int, previous_tokens: int | None = None) -> str:
    feedback = ""
    if previous_tokens is not None:
        if previous_tokens > MAX_TOKENS:
            feedback = f"上一版压缩结果仍有 {previous_tokens} token，必须继续删减。\n"
        elif previous_tokens < MIN_TOKENS:
            feedback = f"上一版压缩结果只有 {previous_tokens} token，压缩过度，需要补回关键规则。\n"
    return f"""你负责把一份过长的 SQL 解题 Skill 重写成紧凑版。
程序按统一 {SKILL_ENCODING} 口径实测当前正文为 {original_tokens} token，必须至少删减 {max(original_tokens - TARGET_TOKENS, 0)} token。
{feedback}
目标压缩到 {TARGET_TOKENS} token 左右，可接受范围为 {MIN_TOKENS} 到 {MAX_TOKENS} token。
这是大幅压缩，不是近义改写。必须把全文重写为紧凑的操作清单。
只保留跨题目可复用的规则，不新增规则，不遗漏关键规则，不改变规则含义。
每条规则最多两行，删除所有具体例子、案例、题号、库表名、单题答案和背景解释。
合并重复或近重复规则；若触发条件或动作不同，不得合并。
保留每条规则的触发条件、操作步骤、例外和禁止事项。
保留必要的 Markdown 层级，但不要保留冗长标题和重复说明。
只返回压缩后的完整 Markdown 正文，不要解释修改过程，不要返回补丁，不要使用外层代码围栏。
本次为第 {attempt} 次压缩尝试。"""


def find_final_skills(root: Path, only_clients: set[str] | None = None):
    rows = []
    for path in sorted(root.glob("train/*/d*/v5.md")):
        cid = path.parents[1].name
        if only_clients and cid not in only_clients:
            continue
        text = path.read_text(encoding="utf-8")
        measurement = skill_token_record(text)
        rows.append(
            {
                "path": path,
                "client": cid,
                "size": path.parent.name,
                "text": text,
                "measurement": measurement,
            }
        )
    return rows


def load_client_models() -> dict:
    config = yaml.safe_load((ROOT / "configs/clients/client_config.yaml").read_text(encoding="utf-8"))
    specs = config["clients"]
    return {
        cid: {
            key: spec[key]
            for key in ("model", "base_url", "api_key_env", "temperature", "extra_body")
            if key in spec
        }
        for cid, spec in specs.items()
    }


def usage_dict(usage: TokenUsage) -> dict:
    return {
        "input_tokens": usage.input_tokens,
        "cached_input_tokens": usage.cached_input_tokens,
        "output_tokens": usage.output_tokens,
        "call_count": usage.call_count,
    }


def compress_one(gateway, model: dict, row: dict) -> dict:
    path: Path = row["path"]
    folder = path.parent
    original = row["text"]
    original_tokens = row["measurement"]["skill_tokens"]
    backup = folder / "v5_压缩前.md"
    output = folder / "v5_压缩后.md"
    record_path = folder / "压缩记录.json"

    if backup.exists() and backup.read_text(encoding="utf-8") != original:
        raise ValueError(f"压缩前备份与当前 v5 不一致 {backup}")
    write_text(backup, original)

    attempts = []
    if record_path.exists():
        previous = read_json(record_path)
        if previous.get("original_sha256") != digest(original):
            raise ValueError(f"原始 Skill 已变化，拒绝复用旧压缩记录 {record_path}")
        if previous.get("completed"):
            verify_compressed(previous, output)
            return previous
        attempts = previous.get("attempts", [])

    final = None
    for old in reversed(attempts):
        text = old.get("output")
        if not text:
            continue
        measurement = skill_token_record(text)
        if (
            not text.startswith(("```", "{", "["))
            and MIN_TOKENS <= measurement["skill_tokens"] <= MAX_TOKENS
        ):
            final = {"skill": text, **measurement}
            break

    if final is None:
        for attempt in range(len(attempts) + 1, MAX_ATTEMPTS + 1):
            previous_tokens = next(
                (item["skill_tokens"] for item in reversed(attempts) if "skill_tokens" in item),
                None,
            )
            prompt = compression_prompt(original_tokens, attempt, previous_tokens)
            messages = [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "skill": original,
                            "measured_skill_tokens": original_tokens,
                            "target_skill_tokens": TARGET_TOKENS,
                            "min_skill_tokens": MIN_TOKENS,
                            "max_skill_tokens": MAX_TOKENS,
                        },
                        ensure_ascii=False,
                    ),
                },
            ]
            try:
                response = gateway.chat(model, messages, OUTPUT_LIMIT)
                usage = response.token_usage
            except Exception as exc:
                attempts.append(
                    {
                        "attempt": attempt,
                        "prompt": prompt,
                        "error": str(exc),
                        "usage": usage_dict(getattr(exc, "token_usage", None) or TokenUsage(call_count=1)),
                    }
                )
                save_json(record_path, {"completed": False, "attempts": attempts})
                raise

            text = normalize_skill(response.content)
            measurement = skill_token_record(text)
            valid = (
                bool(text)
                and not text.startswith(("```", "{", "["))
                and MIN_TOKENS <= measurement["skill_tokens"] <= MAX_TOKENS
            )
            attempts.append(
                {
                    "attempt": attempt,
                    "prompt": prompt,
                    "output": text,
                    "usage": usage_dict(usage),
                    **measurement,
                    "accepted": valid,
                }
            )
            save_json(
                record_path,
                {
                    "completed": False,
                    "original_file": path.name,
                    "original_sha256": digest(original),
                    "original_skill_tokens": original_tokens,
                    "attempts": attempts,
                },
            )
            if valid:
                final = {"skill": text, **measurement}
                break

    if final is None:
        raise ValueError(f"压缩 {MAX_ATTEMPTS} 次后仍未达到 {MIN_TOKENS}~{MAX_TOKENS} token {path}")

    write_text(output, final["skill"])
    record = {
        "completed": True,
        "client": row["client"],
        "size": row["size"],
        "model": model["model"],
        "original_file": path.name,
        "original_sha256": digest(original),
        "original_skill_tokens": original_tokens,
        "compressed_file": output.name,
        "compressed_sha256": digest(final["skill"]),
        "compressed_skill_tokens": final["skill_tokens"],
        "skill_token_basis": SKILL_TOKEN_BASIS,
        "target_skill_tokens": TARGET_TOKENS,
        "min_skill_tokens": MIN_TOKENS,
        "max_skill_tokens": MAX_TOKENS,
        "attempts": attempts,
    }
    save_json(record_path, record)
    return record


def verify_compressed(record: dict, output: Path) -> None:
    text = output.read_text(encoding="utf-8")
    measurement = skill_token_record(text)
    if (
        record.get("compressed_sha256") != digest(text)
        or record.get("compressed_skill_tokens") != measurement["skill_tokens"]
        or not MIN_TOKENS <= measurement["skill_tokens"] <= MAX_TOKENS
    ):
        raise ValueError(f"压缩结果与记录不一致 {output}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--根目录", dest="root", type=Path, default=DEFAULT_ROOT, help="数据量敏感性实验批次目录")
    parser.add_argument("--仅客户端", dest="only_clients", nargs="+", default=None, help="只压缩这些客户端，例如 client_1")
    parser.add_argument("--live", action="store_true", help="正式调用模型并写出压缩结果")
    args = parser.parse_args(argv)

    rows = find_final_skills(args.root, set(args.only_clients) if args.only_clients else None)
    over = [row for row in rows if row["measurement"]["skill_over_limit"]]
    print(f"共发现 {len(rows)} 份最终 Skill，其中超过 {SKILL_MAX_TOKENS} token 的有 {len(over)} 份")
    for row in over:
        print(f"  {row['client']}/{row['size']}: {row['measurement']['skill_tokens']} token")
    if not args.live:
        print("仅检查，未调用模型，未写入结果")
        return 0
    if not over:
        print("没有需要压缩的 Skill")
        return 0

    from src.common.model_client import TrainingGateway

    models = load_client_models()
    needed_clients = sorted({row["client"] for row in over})
    missing = [cid for cid in needed_clients if cid not in models]
    if missing:
        raise ValueError(f"客户端配置缺失 {missing}")
    gateway = TrainingGateway([models[cid] for cid in needed_clients], 120, ROOT / ".env")

    results = []
    for row in over:
        print(f"开始压缩 {row['client']}/{row['size']}，原 {row['measurement']['skill_tokens']} token", flush=True)
        record = compress_one(gateway, models[row["client"]], row)
        results.append(record)
        print(
            f"完成 {row['client']}/{row['size']}：{record['original_skill_tokens']} → "
            f"{record['compressed_skill_tokens']} token",
            flush=True,
        )

    summary_path = args.root / "超限Skill压缩汇总.csv"
    with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "client",
                "size",
                "model",
                "original_skill_tokens",
                "compressed_skill_tokens",
                "original_file",
                "compressed_file",
            ],
        )
        writer.writeheader()
        for record in results:
            writer.writerow({key: record[key] for key in writer.fieldnames})
    print(f"压缩汇总 {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
