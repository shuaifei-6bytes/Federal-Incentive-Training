"""先做空 Skill 基线，再由同一个 Hy4-Flash 依次加载八份最终 Skill 评测。
默认预览。加 --live 正式评测，--live --baseline-only 可提前单独跑基线。
相同 --run-id 下已完成的问题（含超时）直接复用。所有分数的分母固定为 200。
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.质量评估脚本 import _common as c


def load_skill(plan, cid):
    folder = plan.folder / "训练" / cid
    path = plan.folder / "最终Skill" / f"{cid}.md"
    if not path.exists() or not (folder / "完成.json").exists():
        raise ValueError(f"尚未完成 {cid} 的 10 轮训练，请核对批次或使用 --baseline-only")
    info = c.read(folder / "完成.json")
    text = c.normalize_skill(path.read_text("utf-8"))
    if (info["plan_sha256"] != plan.signature or info["client"] != cid
            or info["rounds"] != c.ROUNDS or info["skill_sha256"] != c.digest(text)
            or not text or c.count_skill_tokens(text) > c.SKILL_MAX_TOKENS):
        raise ValueError(f"最终 Skill 与训练记录不符或超长 {path}")
    return text


def evaluate_group(plan, gateway, name, skill, workers):
    folder = plan.folder / "Hy4Flash评测" / name / "作答"

    def one(q):
        return c.answer(plan, gateway, "evaluation", folder, q, skill)

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, c.TEST_SIZE, workers):
            rows.extend(pool.map(one, plan.test[start:start+workers]))
            if len(rows) % 20 < workers or len(rows) == c.TEST_SIZE:
                print(f"{name}  {len(rows)}/{c.TEST_SIZE}  "
                      f"超时 {sum(r['timed_out'] for r in rows)}", flush=True)
    if [r["question_id"] for r in rows] != plan.manifest["test"]:
        raise ValueError(f"{name} 测试题单或顺序异常")
    return rows


def summarize(name, skill, rows, base, evaluator):
    if len(rows) != c.TEST_SIZE or len(base) != c.TEST_SIZE:
        raise ValueError("对比须包含完整的两组 200 道题")
    pairs = []
    for row, ref in zip(rows, base):
        if (row["question_id"] != ref["question_id"] or not row["completed"]
                or not ref["completed"] or ref["skill_sha256"] != c.digest("")
                or row["skill_sha256"] != c.digest(skill)):
            raise ValueError("评测记录与基线未对齐")
        before, after = ref["is_correct"], row["is_correct"]
        change = "不变" if before == after else ("错转对" if after else "对转错")
        pairs.append({
            "序号": row["index"], "题号": row["question_id"], "数据库": row["db_id"],
            "裸测答对": int(before), "本组答对": int(after), "变化": change,
            "裸测状态": ref["status"], "本组状态": row["status"],
        })
    correct = sum(r["is_correct"] for r in rows)
    gain = correct - sum(r["is_correct"] for r in base)
    return {
        "排名": "", "组别": name, "Skill来源模型": c.CLIENTS.get(name, "空白 Skill"),
        "评测模型": evaluator, "Skill正文token": c.count_skill_tokens(skill),
        "总题数": c.TEST_SIZE, "答对": correct, "准确率(%)": 100 * correct / c.TEST_SIZE,
        "较裸测增益(百分点)": 100 * gain / c.TEST_SIZE,
        "错转对": sum(p["变化"] == "错转对" for p in pairs),
        "对转错": sum(p["变化"] == "对转错" for p in pairs),
        "超时": sum(r["timed_out"] for r in rows),
        "截断或空回答": sum(r["status"] in ("truncated", "empty") for r in rows),
    }, pairs


def rank(results):
    ranked = sorted(results[1:], key=lambda r: -r["答对"])
    for i, item in enumerate(ranked, 1):
        item["排名"] = (ranked[i-2]["排名"] if i > 1 and item["答对"] == ranked[i-2]["答对"] else i)
    return [results[0], *ranked]


def run(plan, gateway, groups, workers=1):
    folder = plan.folder / "Hy4Flash评测"
    base = None
    results = []
    for name, skill in groups.items():
        rows = evaluate_group(plan, gateway, name, skill, workers)
        if name == "baseline":
            base = rows
        summary, pairs = summarize(name, skill, rows, base, plan.eval_model["model"])
        results.append(summary)
        c.save_csv(folder / name / "逐题对比.csv", pairs)
        c.save_csv(folder / name / "成绩.csv", [summary])
        print(f"{name}  {summary['答对']}/{c.TEST_SIZE}  "
              f"相对裸测 {summary['较裸测增益(百分点)']:+.2f} 个百分点", flush=True)
    if len(results) == len(c.CLIENTS) + 1:
        results = rank(results)
        c.save_csv(folder / "评测汇总.csv", results)
        print("排名已保存", folder / "评测汇总.csv")
    return results


def main():
    p = c.parser(__doc__)
    p.add_argument("--baseline-only", action="store_true", help="仅进行一次空 Skill 基线")
    p.add_argument("--workers", type=int, default=1, help="同组内并行题数，默认顺序作答")
    args = p.parse_args()
    if not 1 <= args.workers <= c.TEST_SIZE:
        p.error("--workers 请指定 1 至 200 的整数")
    plan = c.Plan(args.run_id)
    plan.models["evaluation"] = plan.eval_model
    c.preview(plan, ["evaluation"])
    print("仅空 Skill 基线，200 题。" if args.baseline_only else
          "空 Skill 基线 + 8 份最终 Skill，各 200 题，共 1800 道。")
    if not args.live:
        for cid in ([] if args.baseline_only else c.CLIENTS):
            path = plan.folder / "最终Skill" / f"{cid}.md"
            state = f"{c.count_skill_tokens(load_skill(plan, cid))} token" if path.is_file() else "待训练"
            print(f"{cid}  {state}")
        print("只读预览。加 --live 正式评测。")
        return
    groups = {"baseline": ""}
    if not args.baseline_only:
        groups.update({cid: load_skill(plan, cid) for cid in c.CLIENTS})
    gateway = plan.connect(["evaluation"])
    c.save(plan.folder / "Hy4Flash评测" / "评测配置.json", {
        "model": plan.eval_model, "plan_sha256": plan.signature,
        "test_sha256": plan.manifest["test_sha256"], "test_size": c.TEST_SIZE,
    })
    run(plan, gateway, groups, args.workers)


if __name__ == "__main__":
    main()
