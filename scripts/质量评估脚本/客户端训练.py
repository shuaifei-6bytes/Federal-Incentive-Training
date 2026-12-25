"""八客户端各自从空白 Skill 训练 10 轮。默认预览，正式执行加 --live。

可用 --clients client_1 client_6 指定部分客户端。--parallel-clients 控制同时训练的
客户端数，每个客户端内部始终按题单顺序逐题执行。原命令续跑，同一客户端不要重复启动。
"""
from __future__ import annotations

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.质量评估脚本 import _common as c


def bounded_skill(text, previous):
    """一轮只反思一次。超限时从尾部逐条去掉规则，避免在句子中间截断。"""
    skill = c.visible(text)
    if skill == "KEEP" and previous:
        skill = previous
    if (not skill or skill == "KEEP" or skill.startswith(("{", "[", "<think>"))
            or not any(line.strip() and not line.lstrip().startswith("#") for line in skill.splitlines())):
        raise ValueError("没有生成完整的 Markdown Skill")
    original = c.count_skill_tokens(skill)
    if original <= c.SKILL_MAX_TOKENS:
        return skill, original
    starts = [m.start() for m in re.finditer(
        r"(?m)^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?(?:\d+[.、)）．]|[-+*][ \t]+)", skill)]
    for stop in reversed(starts[1:]):
        lines = skill[:stop].rstrip().splitlines()
        while lines and (not lines[-1].strip() or lines[-1].lstrip().startswith("#")):
            lines.pop()
        candidate = "\n".join(lines).strip()
        if candidate and c.count_skill_tokens(candidate) <= c.SKILL_MAX_TOKENS:
            return candidate, original
    raise ValueError("Skill 超限且未找到可保留的完整规则")


def reflect(plan, gateway, cid, number, batch, rows, previous, folder):
    cases = []
    for q, row in zip(batch, rows, strict=True):
        if (q["question_id"] != row["question_id"] or q["round"] != number
                or row["skill_sha256"] != c.digest(previous) or not row["completed"]):
            raise ValueError("本轮题号、作答状态或输入 Skill 不匹配")
        cases.append({
            "question": q["question"], "evidence": q["evidence"], "schema": q["schema"],
            "prediction": row["sql"], "reference": q["SQL"], "correct": row["is_correct"],
            "execution_error": row["execution_error"],
        })
    if len(cases) != c.BATCH:
        raise ValueError("收齐本轮 10 条记录后才能反思")
    payload = {"round": number, "skill": previous, "questions": cases}
    signature = c.digest([plan.signature, cid, payload])
    path = folder / "反思.json"
    old = c.read(path) if path.exists() else {}
    if old and old["input_sha256"] != signature:
        raise ValueError(f"反思输入已变化 {path}")
    if old.get("completed"):
        if (c.digest(old["skill"]) != old["skill_sha256"] or not old["skill"]
                or c.count_skill_tokens(old["skill"]) != old["skill_tokens"]
                or old["skill_tokens"] > c.SKILL_MAX_TOKENS):
            raise ValueError(f"历史 Skill 校验失败 {path}")
        return old

    record = {
        "client": cid, "model": plan.models[cid]["model"], "round": number,
        "input_sha256": signature, "previous_sha256": c.digest(previous),
        "question_ids": [q["question_id"] for q in batch],
        "correct": sum(r["is_correct"] for r in rows),
        "timeouts": sum(r["timed_out"] for r in rows), "completed": False,
    }
    try:
        response = c.call(gateway, plan.models[cid], plan.reflect, payload, c.QUESTION_SECONDS)
        record["usage"] = asdict(response.token_usage)
        skill, original = bounded_skill(response.content, previous)
    except (TimeoutError, c.ModelError, ValueError) as exc:
        c.save(path, {**record, "error": str(exc)})
        raise RuntimeError(f"{cid} 第 {number} 轮反思失败，已保存作答，续跑从反思开始。{exc}") from exc
    record.update(completed=True, skill=skill, original_tokens=original,
                  skill_tokens=c.count_skill_tokens(skill), skill_sha256=c.digest(skill),
                  trimmed=original > c.SKILL_MAX_TOKENS)
    c.save(path, record)
    return record


def train_client(plan, gateway, cid):
    root = plan.folder / "训练" / cid
    skill = ""
    summary = []
    for number, batch in enumerate(plan.batches(), 1):
        folder = root / f"round_{number:02d}"
        rows = [c.answer(plan, gateway, cid, folder / "作答", q, skill) for q in batch]
        record = reflect(plan, gateway, cid, number, batch, rows, skill, folder)
        skill = record["skill"]
        c.write(folder / "Skill.md", skill + "\n")
        summary.append({
            "轮次": number, "答对": record["correct"], "超时": record["timeouts"],
            "原始正文token": record["original_tokens"], "实际正文token": record["skill_tokens"],
            "按完整规则裁短": record["trimmed"], "Skill_SHA256": record["skill_sha256"],
        })
        c.save_csv(root / "逐轮汇总.csv", summary)
        extra = "（已按完整规则裁短）" if record["trimmed"] else ""
        print(f"{cid} 第 {number:02d} 轮  {record['correct']}/{c.BATCH}  "
              f"超时 {record['timeouts']}  Skill {record['skill_tokens']} token{extra}", flush=True)
    c.write(plan.folder / "最终Skill" / f"{cid}.md", skill + "\n")
    c.save(root / "完成.json", {"client": cid, "plan_sha256": plan.signature,
                              "rounds": len(summary), "skill_sha256": c.digest(skill)})


def main():
    p = c.parser(__doc__)
    p.add_argument("--clients", nargs="+", choices=list(c.CLIENTS), default=list(c.CLIENTS))
    p.add_argument("--parallel-clients", type=int, default=1, help="并行客户端数，默认 1")
    args = p.parse_args()
    if len(set(args.clients)) != len(args.clients) or not 1 <= args.parallel_clients <= len(c.CLIENTS):
        p.error("客户端不能重复，--parallel-clients 需在 1 至 8 之间")
    plan = c.Plan(args.run_id)
    c.preview(plan, args.clients)
    print(f"{len(args.clients)} 个客户端，各自从空白开始，每轮 10 题后反思一次，共 10 轮。")
    if not args.live:
        print("只读预览。加 --live 正式训练。")
        return
    gateway = plan.connect(args.clients)
    with ThreadPoolExecutor(max_workers=args.parallel_clients) as pool:
        tasks = {cid: pool.submit(train_client, plan, gateway, cid) for cid in args.clients}
        failed = []
        for cid, task in tasks.items():
            try:
                task.result()
            except Exception as exc:
                failed.append(cid)
                print(f"{cid} 暂停，{exc}", file=sys.stderr, flush=True)
        if failed:
            raise SystemExit(f"未完成 {', '.join(failed)}，排除故障后可按原命令续跑。")
    print("已保存", plan.folder / "最终Skill")


if __name__ == "__main__":
    main()
