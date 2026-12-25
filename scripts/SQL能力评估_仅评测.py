"""串行评测 SQL 能力评估的最终 v5 Skill；默认只做离线核对。"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import SQL能力评估 as m

CLIENTS = [2, 4, 5, 6, 7, 9]


def read_records(folder, ids):
    rows = []
    for qid in ids:
        path = folder / f"{qid}.json"
        if not path.exists():
            raise ValueError(f"缺少逐题记录：{path}")
        row = m.base.read_json(path)
        if not row.get("completed") or not isinstance(row.get("is_correct"), bool):
            raise ValueError(f"逐题记录尚未完成判分：{path}")
        rows.append(row)
    return rows


def load_or_run_baseline(plan, gateway, ids, workers, live):
    folder = plan.folder / "G1_基线"
    freeze = plan.folder / "G1_基线.sha256"
    if freeze.exists():
        rows = read_records(folder, ids)
        if freeze.read_text("utf-8") != m.base.fingerprint(rows):
            raise ValueError("无 Skill 基线冻结哈希与逐题记录不一致")
        print(f"复用无 Skill 基线：{sum(r['is_correct'] for r in rows)}/{len(rows)}", flush=True)
        return rows
    if not live:
        print(f"待运行无 Skill 基线：{len(ids)} 题", flush=True)
        return None
    rows = m.solve(plan, gateway, folder, m.SERVER, ids, "", workers)
    m.freeze(freeze, m.base.fingerprint(rows))
    print(f"无 Skill 基线完成：{sum(r['is_correct'] for r in rows)}/{len(rows)}", flush=True)
    return rows


def skill_rows(plan):
    path = plan.folder / "仅反思进度.csv"
    if not path.exists():
        raise ValueError("缺少仅反思进度.csv，无法核对最终 Skill")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["客户端"]: row for row in csv.DictReader(stream)}


def load_skill(plan, cid, progress):
    row = progress.get(cid)
    if not row or int(row["完成轮数"]) != 5:
        raise ValueError(f"{cid} 未完成五轮反思")
    path = plan.folder / f"G1_{cid}" / "v5.md"
    if not path.exists():
        raise ValueError(f"缺少最终 Skill：{path}")
    skill = path.read_text("utf-8")
    if m.base.digest(skill) != row["技能SHA256"]:
        raise ValueError(f"最终 Skill 与反思进度哈希不一致：{path}")
    return skill, row


def save_results(plan, rows):
    if not rows:
        return
    path = plan.folder / "仅评测结果.csv"
    merged = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            merged = {row["客户端"]: row for row in csv.DictReader(stream)}
    for row in rows:
        merged[row["客户端"]] = row
    ordered = [merged[cid] for cid in plan.clients if cid in merged]
    m.save_csv(path, ordered)


def run(plan, gateway, clients, ids, workers):
    group = plan.manifest["index"]["groups"][0]
    arm = replace(plan, manifest={**plan.manifest, "schedule": group})
    baseline = load_or_run_baseline(arm, gateway, ids, workers, True)
    progress = skill_rows(plan)
    results = []
    for cid in clients:
        skill, meta = load_skill(plan, cid, progress)
        folder = plan.folder / f"G1_{cid}"
        print(f"开始评测 {cid} 的 v5，{len(ids)} 题", flush=True)
        rows = m.solve(arm, gateway, folder, m.SERVER, ids, skill, workers)
        paired = m.paired(baseline, rows)
        row = {
            "客户端": cid,
            "模型": plan.models[cid]["model"],
            "基线答对": paired["基线答对"],
            "带技能答对": paired["带技能答对"],
            "题数": paired["题数"],
            "错转对": paired["错转对"],
            "对转错": paired["对转错"],
            "R": paired["R"],
            "正文Token": meta["正文Token"],
            "技能SHA256": meta["技能SHA256"],
        }
        results.append(row)
        save_results(plan, results)
        print(f"完成 {cid}：R={row['R']:+.2%}", flush=True)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="正式调用 Step-5 评测")
    parser.add_argument("--clients", type=int, nargs="+", choices=range(1, 11),
                        default=[2, 4, 5, 7], help="串行评测的客户端编号")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3,
                        help="每份 Skill 内部的作答并发上限")
    args = parser.parse_args(argv)

    data = m.prepare()
    plan = m.build_plan(data, CLIENTS)
    m.check_run(plan, args.live)
    group = plan.manifest["index"]["groups"][0]
    ids = group["validation"]
    clients = [f"client_{i}" for i in args.clients]
    progress = skill_rows(plan)
    for cid in clients:
        load_skill(plan, cid, progress)
    print(f"待评测客户端：{'、'.join(clients)}", flush=True)
    print(f"每端验证题数：{len(ids)}；客户端之间串行", flush=True)
    arm = replace(plan, manifest={**plan.manifest, "schedule": group})
    if not args.live:
        load_or_run_baseline(arm, None, ids, args.workers, False)
        print("准备完成；未调用模型、未写评测记录。", flush=True)
        return

    from src.common.model_client import TrainingGateway

    m.count_skill_tokens("")
    gateway = TrainingGateway(list(plan.models.values()), 120, m.ROOT / ".env")
    run(plan, gateway, clients, ids, args.workers)


if __name__ == "__main__":
    main()
