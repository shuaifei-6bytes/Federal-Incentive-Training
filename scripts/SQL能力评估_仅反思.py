"""串行运行 SQL 能力评估的客户端反思阶段；默认只做离线核对。"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import SQL能力评估 as m

CLIENTS = [2, 4, 5, 6, 7, 9]


def read_feedback(plan):
    """核对公共作答与错误反馈文件，返回按原五轮分组的错误映射。"""
    folder = plan.folder / "G1_反馈"
    freeze = plan.folder / "G1_反馈.sha256"
    summary_path = plan.folder / "G1_错误反馈.json"
    if not freeze.exists() or not summary_path.exists():
        raise ValueError("缺少 Step-5 公共作答冻结文件或错误反馈汇总")

    group = plan.manifest["index"]["groups"][0]
    ids = sum(group["rounds"], [])
    records = []
    for qid in ids:
        path = folder / f"{qid}.json"
        if not path.exists():
            raise ValueError(f"公共作答缺少记录：{path}")
        row = m.base.read_json(path)
        if not row.get("completed") or not isinstance(row.get("is_correct"), bool):
            raise ValueError(f"公共作答尚未完成判分：{path}")
        records.append(row)

    if freeze.read_text("utf-8") != m.base.fingerprint(records):
        raise ValueError("公共作答冻结哈希与逐题记录不一致")

    summary = m.base.read_json(summary_path)
    wrong = [row for row in records if not row["is_correct"]]
    expected = {
        row["question_id"]: row["execution_error"] or "模型 SQL 结果不符"
        for row in wrong
    }
    feedback = summary.get("feedback", [])
    actual = {row["question_id"]: row["error"] for row in feedback}
    if (summary.get("total") != len(records)
            or summary.get("correct") != sum(row["is_correct"] for row in records)
            or summary.get("wrong") != len(wrong)
            or len(feedback) != len(wrong)
            or actual != expected):
        raise ValueError("错误反馈汇总与 100 道公共作答记录不一致")

    batches = []
    for number, batch in enumerate(group["rounds"], 1):
        failed = [qid for qid in batch if qid in expected]
        if not failed:
            raise ValueError(f"第 {number} 轮没有错题，不能形成新的反思版本")
        batches.append((number, failed))
    return expected, batches, records


def completed_clients(plan):
    path = plan.folder / "执行.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    done = {
        row["客户端"]
        for row in rows
        if row["客户端"] in plan.clients and int(row["E题数"]) == m.E_SIZE
    }
    return [cid for cid in plan.clients if cid in done]


def select_clients(plan, requested):
    done = completed_clients(plan)
    if requested:
        selected = [f"client_{i}" for i in requested]
        missing = [cid for cid in selected if cid not in done]
        if missing:
            raise ValueError(f"客户端基础能力尚未完成：{', '.join(missing)}")
        return selected
    return done


def save_progress(plan, rows):
    if not rows:
        return
    path = plan.folder / "仅反思进度.csv"
    merged = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            merged = {row["客户端"]: row for row in csv.DictReader(stream)}
    for row in rows:
        merged[row["客户端"]] = row
    ordered = [merged[cid] for cid in plan.clients if cid in merged]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(ordered[0]))
    writer.writeheader()
    writer.writerows(ordered)
    m.base.write_text(path, "\ufeff" + buf.getvalue())


def run(plan, gateway, clients, batches, errors):
    group = plan.manifest["index"]["groups"][0]
    arm = m.replace(plan, manifest={**plan.manifest, "schedule": group})
    progress = []
    for cid in clients:
        folder = plan.folder / f"G1_{cid}"
        print(f"开始 {cid} 串行反思，共 5 轮", flush=True)
        skill, edits, cut = m.reflect(arm, gateway, cid, folder, errors)
        final = folder / "v5.md"
        if not final.exists() or final.read_text("utf-8") != skill:
            raise ValueError(f"第五版 Skill 未保存或内容不一致：{final}")
        row = {
            "客户端": cid,
            "模型": plan.models[cid]["model"],
            "完成轮数": 5,
            "各轮错题数": "/".join(str(len(ids)) for _, ids in batches),
            "正文Token": m.count_skill_tokens(skill),
            "精简次数": edits,
            "保留完整行次数": cut,
            "技能SHA256": m.base.digest(skill),
            "目录": str(folder),
        }
        progress.append(row)
        save_progress(plan, progress)
        print(f"完成 {cid}，五版 Skill 已保存到 {folder}", flush=True)
    return progress


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="正式调用客户端模型生成 Skill")
    parser.add_argument("--clients", type=int, nargs="+", choices=range(1, 11),
                        help="只反思指定且已完成基础能力的客户端；默认选择全部已完成端")
    args = parser.parse_args(argv)

    data = m.prepare()
    plan = m.build_plan(data, CLIENTS)
    m.check_run(plan, args.live)
    errors, batches, records = read_feedback(plan)
    clients = select_clients(plan, args.clients)

    print(f"公共作答 {len(records)} 题：答对 {sum(r['is_correct'] for r in records)}，"
          f"错题 {len(errors)}", flush=True)
    print("五轮错题数：" + " / ".join(str(len(ids)) for _, ids in batches), flush=True)
    print("本次串行反思客户端：" + ("、".join(clients) if clients else "无"), flush=True)
    if not args.live:
        print("准备完成；未调用模型、未写反思记录。", flush=True)
        return
    if not clients:
        raise ValueError("没有已完成基础能力且可反思的客户端")

    from src.common.model_client import TrainingGateway

    m.count_skill_tokens("")
    gateway = TrainingGateway(list(plan.models.values()), 120, m.ROOT / ".env")
    run(plan, gateway, clients, batches, errors)


if __name__ == "__main__":
    main()
