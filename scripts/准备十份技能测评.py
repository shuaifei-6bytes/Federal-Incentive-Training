"""汇总十份最终 Skill，检查身份、完成状态和长度，生成服务器测评输入目录。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def 文件摘要(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def 写json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_source = "records/能力解耦验证_100题表格任务/十客户端重新训练_模型自主Skill_20261218_123454/02_客户端技能生成/最终技能"
    parser.add_argument("--技能来源", default=default_source, help="十个客户端最终 Skill 的父目录")
    parser.add_argument("--输出目录")
    args = parser.parse_args()

    from src.common.skill_tokens import SKILL_ENCODING, SKILL_MAX_TOKENS, skill_token_record

    specs = yaml.safe_load((ROOT / "configs/clients/client_config.yaml").read_text(encoding="utf-8"))["clients"]
    source_root = Path(args.技能来源)
    if not source_root.is_absolute():
        source_root = ROOT / source_root
    sources = {f"client_{i}": source_root / f"client_{i}" for i in range(1, 11)}

    if args.输出目录:
        output = Path(args.输出目录)
        if not output.is_absolute():
            output = ROOT / output
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = ROOT / "records/能力解耦验证_100题表格任务" / f"十份技能服务器测评_{stamp}"
    skills_dir = output / "输入技能"
    if skills_dir.exists() and any(skills_dir.iterdir()):
        raise ValueError(f"输入目录已有内容，请换一个目录：{skills_dir}")
    skills_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    for cid in sorted(specs):
        source = sources[cid]
        skill = source / "skill.md"
        info_path = source / "token_usage.json"
        if not skill.is_file() or not info_path.is_file():
            raise ValueError(f"{cid} 缺少 Skill 或 token_usage.json")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("status") != "completed" or info.get("is_example") is not False:
            raise ValueError(f"{cid} 不是已完成的真实 Skill")
        if info.get("client_id") != cid or info.get("model") != specs[cid]["model"]:
            raise ValueError(f"{cid} 身份或模型不匹配")
        text = skill.read_text(encoding="utf-8-sig")
        measurement = skill_token_record(text)
        if measurement["skill_over_limit"]:
            raise ValueError(f"{cid} Skill 超限：{measurement['skill_tokens']} token（{SKILL_ENCODING}）")
        target = skills_dir / cid
        target.mkdir()
        shutil.copy2(skill, target / "skill.md")
        shutil.copy2(info_path, target / "token_usage.json")
        写json(target / "技能token数.json", {
            "tokens": measurement["skill_tokens"], "limit": SKILL_MAX_TOKENS,
            "encoding": SKILL_ENCODING, "limit_enforced": True, **measurement,
        })
        manifest[cid] = {
            "model": specs[cid]["model"],
            "source": str(source.relative_to(ROOT)),
            "skill_sha256": 文件摘要(skill),
            **measurement,
        }

    if set(manifest) != set(specs):
        raise ValueError("最终 Skill 名单不是十个客户端")
    inputs = ROOT / "dataset/buyer/validation/inputs.jsonl"
    questions = [json.loads(line) for line in inputs.read_text(encoding="utf-8").splitlines() if line.strip()]
    with (output / "验证题单.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["序号", "question_id", "SpreadsheetBench来源id", "题型"])
        for index, question in enumerate(questions, 1):
            writer.writerow([index, question["question_id"], question["id"], question["instruction_type"]])
    写json(
        output / "输入清单.json",
        {
            "version": 2,
            "skills_dir": str(skills_dir.relative_to(ROOT)),
            "clients": manifest,
            "serial": True,
            "one_skill_per_run": True,
            "dataset": {
                "benchmark": "SpreadsheetBench",
                "inputs": str(inputs.relative_to(ROOT)),
                "inputs_sha256": 文件摘要(inputs),
                "count": len(questions),
                "question_ids": [q["question_id"] for q in questions],
                "note": "第 4 题已由 146-49 替换为 384-4，其余 99 题不变",
            },
        },
    )
    print(f"十份 Skill 已准备：{skills_dir}")
    for cid, row in manifest.items():
        print(f"{cid} {row['model']} {row['skill_tokens']} token")


if __name__ == "__main__":
    main()
