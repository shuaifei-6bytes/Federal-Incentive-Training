# -*- coding: utf-8 -*-
"""用 Step-5 评测指定客户端在数据量敏感性实验中生成的 6 份最终 Skill。

默认只做本地准备，不调用模型、不写结果。加 --live 才正式评测。
评测使用原实验预留的 200 道 SQL 验证题，并额外跑一份无 Skill 基线。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import 数据量敏感性实验 as experiment
from src.common.skill_tokens import SKILL_TOKEN_BASIS, count_skill_tokens, skill_token_record

DEFAULT_ROOT = ROOT / "records/数据量敏感性实验/client_1-client_4-client_6_seed42"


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


def check_resume(output_root: Path, run_info: dict) -> bool:
    """结果目录非空时，只允许完全同配置的断点续跑。"""
    if not output_root.exists() or not any(output_root.iterdir()):
        return False
    run_path = output_root / "run.json"
    if not run_path.is_file():
        raise FileExistsError(f"结果目录非空且缺少 run.json，拒绝覆盖 {output_root}")
    if read_json(run_path) != run_info:
        raise ValueError(f"结果目录已有不同评测配置，拒绝混用 {output_root}")
    return True


def load_baseline_result(plan, baseline_dir: Path):
    """复用已有无 Skill 基线，只校验请求签名和 Skill 哈希，不调用模型。"""
    records = []
    for qid in plan.manifest["validation"]:
        path = baseline_dir / f"{qid}.json"
        if not path.is_file():
            raise FileNotFoundError(f"无 Skill 基线缺少题目记录 {path}")
        record = experiment.answer(
            plan, None, "step-5", baseline_dir, qid, "", reuse_incomplete=True
        )
        if record.get("question_id") != qid or record.get("skill_sha256") != digest(""):
            raise ValueError(f"无 Skill 基线题号或 Skill 哈希不符 {path}")
        records.append(record)
    correct = {r["question_id"] for r in records if r.get("completed") and r["is_correct"]}
    completed = {r["question_id"] for r in records if r.get("completed")}
    failed = set(plan.manifest["validation"]) - completed
    return experiment.EvaluationResult(
        correct, completed, failed, experiment.usage_summary(records)
    )


def load_plan(batch_root: Path, client: str):
    try:
        prefix, seed_text = batch_root.name.rsplit("_seed", 1)
        seed = int(seed_text)
    except ValueError as exc:
        raise ValueError(f"无法从批次目录名解析 seed {batch_root}") from exc
    clients = prefix.split("-")
    if not clients or any(not name.startswith("client_") for name in clients):
        raise ValueError(f"无法从批次目录名解析客户端 {batch_root}")
    plan = experiment.make_plan(clients, seed)
    manifest_path = batch_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if read_json(manifest_path) != plan.manifest:
        raise ValueError("批次 manifest 与当前脚本计划不一致，拒绝混用")
    if client not in plan.clients:
        raise ValueError(f"客户端不在批次中 {client}")
    return plan


def load_skills(plan, batch_root: Path, client: str, only_pre_compression=False, allow_over_limit=False):
    skills = []
    for size in experiment.ROUND_SIZES:
        folder = batch_root / "train" / client / f"d{size:02d}"
        summary = read_json(folder / "summary.json")
        raw_path = folder / "v5_压缩前.md"
        if only_pre_compression:
            if not raw_path.is_file():
                continue
            skill_path = raw_path
        else:
            skill_path = folder / "v5_压缩后.md"
            if not skill_path.is_file():
                skill_path = folder / "v5.md"
        skill = skill_path.read_text(encoding="utf-8")
        if summary["client"] != client or summary["size"] != size:
            raise ValueError(f"训练结果与计划不符 {folder}")
        if summary["model"] != plan.models[client]["model"]:
            raise ValueError(f"客户端模型不一致 {folder}")
        measurement = skill_token_record(skill)
        if not only_pre_compression and not allow_over_limit and measurement["skill_tokens"] > 2100:
            raise ValueError(f"Skill 超过评测允许的 2100 token {skill_path}")
        skills.append(
            {
                "client": client,
                "size": size,
                "model": summary["model"],
                "training_questions": summary["training_questions"],
                "train_usage": summary.get("train_usage", {}),
                "skill": skill,
                "skill_file": str(skill_path),
                "skill_sha256": digest(skill),
                **skill_token_record(skill),
            }
        )
    return skills


def evaluate_selected(plan, gateway, output_root: Path, skills, workers: int, limit: int | None, baseline_dir: Path | None = None):
    if limit is not None:
        plan.manifest["validation"] = plan.manifest["validation"][:limit]
    ids = plan.manifest["validation"]
    if not ids:
        raise ValueError("验证题单为空")

    # evaluate_one 只借用 plan.folder 决定输出目录。
    plan.folder = output_root
    baseline = (
        load_baseline_result(plan, baseline_dir)
        if baseline_dir is not None
        else experiment.evaluate_one(plan, gateway, "no_skill", "", workers)
    )
    rows = []
    previous = {}
    groups = [
        {
            "client": "no_skill",
            "model": "step-5",
            "size": 0,
            "training_questions": 0,
            "train_usage": {},
            "skill": "",
            "skill_tokens": 0,
        },
        *skills,
    ]
    for group in groups:
        cid = group["client"]
        size = group["size"]
        if size:
            result = experiment.evaluate_one(
                plan, gateway, f"{cid}_d{size:02d}", group["skill"], workers
            )
        else:
            result = baseline
        correct = result.correct
        usage = result.usage
        trained = group.get("train_usage", {})
        last = previous.get(cid, baseline)
        common_base = baseline.completed & result.completed
        base_paired = baseline.correct & common_base
        result_paired = result.correct & common_base
        common_last = last.completed & result.completed
        last_paired = last.correct & common_last
        result_last_paired = result.correct & common_last
        rows.append(
            {
                "客户端": cid,
                "模型": group["model"],
                "每轮题量": size,
                "累计训练题数": group["training_questions"],
                "Skill正文Token": count_skill_tokens(group["skill"]),
                "Skill计量口径": SKILL_TOKEN_BASIS,
                "验证题数": len(ids),
                "完成题数": len(result.completed),
                "技术失败题数": len(result.failed),
                "正确题数": len(correct),
                "执行正确率(%)": 100 * len(correct) / len(result.completed)
                if result.completed
                else None,
                "全量分母正确率(%)": 100 * len(correct) / len(ids),
                "相对无Skill提升(百分点)": 100
                * (len(result_paired) - len(base_paired))
                / len(common_base)
                if common_base
                else None,
                "较上一档提升(百分点)": 100
                * (len(result_last_paired) - len(last_paired))
                / len(common_last)
                if common_last
                else None,
                "相对无Skill错转对": len(result_paired - base_paired),
                "相对无Skill对转错": len(base_paired - result_paired),
                "训练输入Token(含缓存)": trained.get("input_tokens", 0),
                "训练缓存命中Token": trained.get("cached_input_tokens", 0),
                "训练输出Token": trained.get("output_tokens", 0),
                "评测输入Token(含缓存)": usage["input_tokens"],
                "评测缓存命中Token": usage["cached_input_tokens"],
                "评测输出Token": usage["output_tokens"],
                "Skill_SHA256": digest(group["skill"]),
            }
        )
        previous[cid] = result

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_text(output_root / "汇总.csv", "\ufeff" + buffer.getvalue())
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--批次目录", dest="batch_root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--客户端", dest="clients", nargs="+", default=["client_4"])
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--题数", dest="limit", type=int, default=None, help="只取前几道，冒烟用")
    parser.add_argument("--仅压缩前", dest="only_pre_compression", action="store_true", help="只评测有 v5_压缩前.md 的 Skill")
    parser.add_argument("--允许超限", dest="allow_over_limit", action="store_true", help="允许评测超过 2100 token 的未压缩 Skill")
    parser.add_argument("--复用基线", dest="baseline_dir", type=Path, default=None, help="复用已有无 Skill 基线目录")
    parser.add_argument("--live", action="store_true", help="正式调用 Step-5 并写出结果")
    args = parser.parse_args(argv)

    clients = list(dict.fromkeys(args.clients))
    plan = load_plan(args.batch_root, clients[0])
    for client in clients[1:]:
        if client not in plan.clients:
            raise ValueError(f"客户端不在批次中 {client}")
    skills = []
    for client in clients:
        skills.extend(
            load_skills(
                plan,
                args.batch_root,
                client,
                args.only_pre_compression,
                args.allow_over_limit,
            )
        )
    if args.only_pre_compression and not skills:
        raise ValueError("没有找到带 v5_压缩前.md 的 Skill")
    output_name = "evaluation_" + "_".join(clients)
    if args.only_pre_compression:
        output_name += "_压缩前"
    if args.allow_over_limit:
        output_name += "_未压缩"
    output_root = args.batch_root / output_name
    question_count = len(plan.manifest["validation"]) if args.limit is None else min(
        args.limit, len(plan.manifest["validation"])
    )
    print(f"客户端 {', '.join(clients)}，最终 Skill {len(skills)} 份")
    for row in skills:
        print(f"  {row['client']} d{row['size']:02d}: {row['skill_tokens']} token")
    if args.baseline_dir is not None:
        print(f"Step-5 验证题 {question_count} 道，复用无 Skill 基线 {args.baseline_dir}")
        expected_calls = question_count * len(skills)
    else:
        print(f"Step-5 验证题 {question_count} 道，另加 1 份无 Skill 基线")
        expected_calls = question_count * (len(skills) + 1)
    print(f"预计作答 {expected_calls} 次，并发 {args.workers}")
    print(f"结果目录 {output_root}")
    if not args.live:
        print("仅准备，未调用模型，未写结果")
        return 0

    run_info = {
        "clients": clients,
        "model": plan.models["step-5"],
        "question_count": question_count,
        "workers": args.workers,
        "validation_sha256": digest(json.dumps(plan.manifest["validation"], ensure_ascii=False)),
        "skills": [
            {
                "size": row["size"],
                "skill_tokens": row["skill_tokens"],
                "skill_sha256": row["skill_sha256"],
                "skill_file": row["skill_file"],
            }
            for row in skills
        ],
    }
    if args.only_pre_compression:
        run_info["skill_version"] = "压缩前"
        run_info["pre_compression_only"] = True
    if args.allow_over_limit:
        run_info["skill_version"] = "未压缩"
        run_info["allow_over_limit"] = True
    if args.baseline_dir is not None:
        run_info["baseline_source"] = str(args.baseline_dir.resolve())
    resuming = check_resume(output_root, run_info)
    if resuming:
        print("检测到同配置断点，跳过已完成题和已记录技术失败题", flush=True)
    else:
        save_json(output_root / "run.json", run_info)

    from src.common.model_client import TrainingGateway

    count_skill_tokens("")
    gateway = TrainingGateway([plan.models["step-5"]], 120, ROOT / ".env")
    rows = evaluate_selected(
        plan, gateway, output_root, skills, args.workers, args.limit, args.baseline_dir
    )
    print(f"评测完成，汇总 {output_root / '汇总.csv'}")
    for row in rows:
        print(
            f"  {row['客户端']} d{row['每轮题量']:02d}: "
            f"{row['正确题数']}/{row['完成题数']} = {row['执行正确率(%)']:.2f}%，"
            f"技术失败 {row['技术失败题数']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
