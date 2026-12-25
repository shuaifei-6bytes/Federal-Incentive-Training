"""开启思考的五客户端 SQL 能力评估。默认只核验题单与配置，不读取密钥或发请求。

从项目根目录预览：python -B -X utf8 scripts/SQL能力评估_开启思考.py
只有显式提供 --live 才会请求模型。--through 指定从头执行到哪一步，原命令可续跑。
  feedback   Step-5 无 Skill 做 100 题，按错题数量均分五轮并冻结公共反馈
  reflect    五端每轮只看当轮公共错题和本端旧 Skill，最终正文保存在 Skills/<客户端>/v5.md
  evaluate   Step-5 在另 200 题上跑一次基线和五份最终 Skill，R 为各自准确率减基线
沿用 SQL 能力评估的冻结题单和判分规则，单独存档，禁止复用关思考时的作答和 Skill。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from collections import Counter
from dataclasses import replace
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import SQL能力评估 as sql

shared = sql.shared
base = sql.base
OUT = ROOT / "records/SQL能力评估_开启思考_Step5测评"
REFLECTION_PROMPT = ROOT / "prompts/SQL能力评估_开启思考/反思.md"
BUYER = "buyer"
BUYER_MODEL = "step-5"
TOKENRHYTHM = "https://tokenrhythm.studio/v1"
QUESTION_TIMEOUT = 120
STAGES = ("feedback", "reflect", "evaluate")
OUTPUT_LIMIT = 8192  # 包含推理和最终答案。截断重试最多 16384，Skill 正文仍最多 2000。

# 与当前 client_config.yaml 的前五个客户端一致，冻结本轮参与端。
CLIENTS = {
    "client_1": ("step-5", {"thinking": {"type": "enabled"}, "reasoning_effort": "medium"}),
    "client_2": ("deepseek-v4.1-flash-1214", {"thinking": {"type": "enabled"}, "reasoning_effort": "medium"}),
    "client_3": ("hy4", {"thinking": {"type": "enabled"}, "reasoning_effort": "low"}),
    "client_4": ("mimo-v2.6-flash", {"thinking": {"type": "enabled"}, "reasoning_effort": "medium"}),
    "client_5": ("glm-5.3-flash", {"thinking": {"type": "enabled"}, "reasoning": {"effort": "medium"}}),
}


def model_spec(source, name, options):
    if source["model"] != name:
        raise ValueError(f"模型配置已变化，预期 {name}，实际 {source['model']}")
    # 只复用接入信息，不能合并旧配置里的思考设置。
    return {
        "model": name, "base_url": source["base_url"], "api_key_env": source["api_key_env"],
        "temperature": 0, "extra_body": options,
    }


def build_plan(data):
    index, questions, schemas = data
    if len(index["groups"]) != 1:
        raise ValueError("本实验只使用一组公共训练题与验证题")
    group = index["groups"][0]
    if (len(index["execution"]) != 200 or len(group["validation"]) != 200
            or [len(batch) for batch in group["rounds"]] != [20] * 5):
        raise ValueError("冻结题单应为 200 道执行题、5 × 20 道训练题、200 道验证题")
    specs = yaml.safe_load((ROOT / "configs/clients/client_config.yaml").read_text("utf-8"))["clients"]
    models = {
        cid: model_spec(specs[cid], name, options)
        for cid, (name, options) in CLIENTS.items()
    }
    # 测评模型独立配置，不借用任何客户端的模型或思考设置。
    models[BUYER] = {
        "model": BUYER_MODEL, "base_url": TOKENRHYTHM,
        "api_key_env": "TOKENRHYTHM_KEY", "temperature": 0,
        "extra_body": {"reasoning_effort": "medium"},
        "question_timeout": QUESTION_TIMEOUT,
    }
    prompts = {k: (shared.PROMPTS / f"{k}.md").read_text("utf-8").strip()
               for k in ("作答", "精简")}
    prompts["反思"] = REFLECTION_PROMPT.read_text("utf-8").strip()
    if not all(prompts.values()):
        raise ValueError("缺少提示词")
    manifest = {
        "protocol": "sql-thinking-v5", "experiment": "SQL能力评估_开启思考",
        "index": index, "clients": list(CLIENTS), "buyer": BUYER_MODEL,
        "models": {role: spec["model"] for role, spec in models.items()},
        "requested_settings": {
            role: {k: spec[k] for k in ("base_url", "temperature", "extra_body")}
            for role, spec in models.items()
        },
        "settings_sha256": base.fingerprint(models), "prompts": prompts, "grading": shared.GRADING,
        "limits": {"client": OUTPUT_LIMIT, "buyer": base.STEP_LIMIT,
                   "reflect": OUTPUT_LIMIT, "hard": base.HARD_LIMIT,
                   "question_timeout": QUESTION_TIMEOUT},
        "skill": {"basis": shared.SKILL_TOKEN_BASIS, "target": shared.TARGET,
                  "limit": sql.SKILL_MAX_TOKENS, "edits": shared.MAX_EDITS, "overflow": "whole-lines"},
    }
    return shared.Plan(OUT, manifest, models, questions, schemas, allow_over_limit_after_edits=True,
                       evaluation_role=BUYER, train_limit=OUTPUT_LIMIT, reflect_limit=OUTPUT_LIMIT)


def requested_effort(spec):
    extra = spec["extra_body"]
    return extra.get("reasoning_effort") or extra.get("reasoning", {}).get("effort", "原生开启")


def preview(plan, through):
    print("SQL 能力评估 · 开启思考（下列为请求设置，服务商可能映射档位）")
    for role, spec in plan.models.items():
        print(f"{role:14} {spec['model']:28} {requested_effort(spec)}")
    print(f"买方接口 {plan.models[BUYER]['base_url']}，仅在本实验中使用上述配置。")
    print("买方请求 medium，实际推理档位取决于基元律动的转发规则。")
    print("买方作答上限 8192 token，截断后重试 16384；每题总时限 120 秒，超时记为失败并继续。")
    print("反思使用公共训练错题的题面、补充知识、表结构、预测 SQL、参考 SQL 和实测差异。")
    group = plan.manifest["index"]["groups"][0]
    n = len(plan.clients)
    counts = {
        "feedback": sum(map(len, group["rounds"])),
        "reflect": n * 5,
        "evaluate": (n + 1) * len(group["validation"]),
    }
    total = sum(counts[s] for s in STAGES[:STAGES.index(through) + 1])
    print(f"截至 {through}，基础请求最多 {total} 次（不含精简和重试，无错轮跳过反思）。")
    print(f"独立记录目录 {plan.folder}")


class CaseFeedbackGrader(sql.FeedbackGrader):
    """沿用原判分，直接比较同一次执行的结果，不把数据库结果行发给客户端。"""

    def compare_results(self, predicted, reference):
        result = super().compare_results(predicted, reference)
        if result.is_correct:
            return result
        cols, rows = predicted
        ref_cols, ref_rows = reference
        n, ref_n = sum(rows.values()), sum(ref_rows.values())
        facts = [result.grader_error, f"预测 {n} 行 {cols} 列，参考 {ref_n} 行 {ref_cols} 列"]
        if cols == ref_cols:
            # 按完整行及重复次数匹配。列数不同的结果不能按行直接比较。
            matched = sum(min(count, rows[row]) for row, count in ref_rows.items())
            facts.append(f"按重复次数匹配后，预测多出 {n - matched} 行，缺少 {ref_n - matched} 行")
            if n == ref_n and rows.keys() != ref_rows.keys():
                # 不能按返回顺序逐行对比。相同行数时再按各列的值与频次定位。
                different = [i for i in range(cols)
                             if column_counts(rows, i) != column_counts(ref_rows, i)]
                if not different:
                    facts.append("各列单独的值和次数均一致，但同一行内的值组合或组合次数不符")
                else:
                    positions = "、".join(str(i + 1) for i in different)
                    facts.append(f"第 {positions} 列的值或出现次数不符")
                    if len(different) == 2:
                        a, b = different
                        if all(ref_rows[swap_columns(row, a, b)] == count
                               for row, count in rows.items()):
                            facts.append(f"本题中对调预测结果第 {a + 1}、{b + 1} 列后与参考结果完全一致")
        return sql.GradeResult(False, "。".join(facts))


def column_counts(rows, index):
    counts = Counter()
    for row, count in rows.items():
        counts[row[index]] += count
    return counts


def swap_columns(row, a, b):
    values = list(row)
    values[a], values[b] = values[b], values[a]
    return tuple(values)


def locate_error(prediction, error):
    """保留 SQLite 原始报错。仅对明确点名、且能唯一匹配的片段标注位置。"""
    token = re.search(r'(?:no such (?:column|table|function)|ambiguous column name): (.+)$'
                      r'|near "([^"]+)": syntax error', error)
    if not token:
        return error
    name = token.group(1) or token.group(2)
    matches = list(re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", prediction, re.I))
    if len(matches) != 1:
        return error
    start = matches[0].start()
    line = prediction.count("\n", 0, start) + 1
    column = start - prediction.rfind("\n", 0, start)
    return f"{error}。报错提及的片段位于预测 SQL 第 {line} 行第 {column} 个字符处"


def training_cases(plan, records):
    """只从买方公共训练的错题组装案例，按冻结题号配对原题、表结构和参考 SQL。"""
    index = plan.manifest["index"]
    group = index["groups"][0]
    ids = [qid for batch in group["rounds"] for qid in batch]
    training = set(ids)
    if ([r["question_id"] for r in records] != ids or len(training) != len(ids)
            or training.intersection(index["execution"]) or training.intersection(group["validation"])):
        raise ValueError("公共训练题号重复、顺序不符或混入执行题、验证题")
    cases = {}
    for row in records:
        qid = row["question_id"]
        if (row["model"] != BUYER_MODEL or row["skill_sha256"] != base.digest("")
                or row.get("request_failed") or not row["completed"] or not isinstance(row["is_correct"], bool)):
            raise ValueError(f"公共训练记录未完成或来源不符，题号 {qid}")
        if row["is_correct"]:
            continue
        q = plan.questions[qid]
        schema = plan.schemas[q["db_id"]]
        required = (q["question"], schema, row["sql"], q["SQL"], row["execution_error"])
        if q["question_id"] != qid or not all(isinstance(s, str) and s.strip() for s in required):
            raise ValueError(f"训练错题缺少可靠的诊断材料，题号 {qid}")
        cases[qid] = {
            "question": q["question"], "evidence": q.get("evidence", ""), "schema": schema,
            "prediction": row["sql"], "reference": q["SQL"],
            "execution_error": locate_error(row["sql"], row["execution_error"]),
        }
    return cases


def balanced_error_batches(error_ids, rounds=5):
    """按公共错题原顺序均分，任意两轮数量最多相差 1。"""
    ids = list(error_ids)
    if rounds < 1 or len(ids) < rounds:
        raise ValueError("错题数量不足，无法保证每轮都有公共反馈")
    quotient, remainder = divmod(len(ids), rounds)
    batches = []
    start = 0
    for number in range(rounds):
        size = quotient + (1 if number < remainder else 0)
        batches.append(ids[start:start + size])
        start += size
    return batches


def reflect_balanced(plan, gateway, cid, folder, errors, batches):
    """所有客户端使用同一组冻结错题分批，各自从空白 Skill 反思五轮。"""
    skill = ""
    cut = edits = 0
    for number, ids in enumerate(batches, 1):
        prompt = shared.messages(plan, "反思", {
            "errors": [errors[qid] for qid in ids], "skill": skill,
        })
        local_ids = [{"question_id": qid} for qid in ids]
        revisions = shared.revise_from_prompt(
            plan, gateway, cid, folder / f"r{number}", skill, local_ids, prompt
        )
        signature = base.fingerprint([plan.models[cid], prompt, plan.reflect_limit])
        if revisions[0]["request_sha256"] != signature:
            raise ValueError(f"{cid} 第 {number} 轮反思请求与预期输入不符")
        raw = revisions[-1]["skill"]
        skill = sql.bounded_skill(raw)
        edits += len(revisions) - 1
        cut += int(skill != raw)
        sql.freeze(folder / f"v{number}.md", skill)
    return skill, edits, cut


class DeadlineGateway:
    """把同一道题的剩余时间传给真实模型，重试也不能突破总时限。"""

    def __init__(self, inner, deadline):
        self.inner = inner
        self.deadline = deadline

    def chat(self, target, messages, max_tokens):
        config = target.client_model if hasattr(target, "client_model") else target
        model = self.inner.models[config["api_key_env"]]
        remaining = max(0.001, self.deadline - time.monotonic())
        return model.chat(
            SimpleNamespace(client_model=config), messages, max_tokens, remaining
        )


def solve_evaluation(plan, gateway, folder, ids, skill, workers):
    """Step-5 验证专用：每题总时限 120 秒，超时落盘为失败题后继续。"""
    local = replace(plan, manifest={**plan.manifest, "schedule": {"validation": ids}})

    def one(qid):
        path = folder / f"{qid}.json"
        deadline = time.monotonic() + QUESTION_TIMEOUT
        try:
            return shared.answer(
                local, DeadlineGateway(gateway, deadline), BUYER, folder, qid, skill
            )
        except RuntimeError as exc:
            if not isinstance(exc.__cause__, TimeoutError):
                raise
            previous = base.read_json(path)
            record = {
                **previous,
                "question_id": qid,
                "skill_sha256": base.digest(skill),
                "sql": "",
                "is_correct": False,
                "execution_error": f"模型请求超时（{QUESTION_TIMEOUT}秒）",
                "request_failed": True,
                "timed_out": True,
                "completed": True,
            }
            base.save(path, record)
            return record

    records = []
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(ids), workers):
            records.extend(pool.map(one, ids[start:start + workers]))
            if len(records) % 50 < workers or len(records) == len(ids):
                print(f"{folder.name} {len(records)}/{len(ids)}", flush=True)
    shared.check_answers(local, BUYER, records, ids, skill)
    return records


def run(plan, gateway, workers, through="evaluate"):
    """先完成五端无 Skill 测试，再依次冻结反馈、生成五份 Skill、用同一买方验证。"""
    index = plan.manifest["index"]
    group = index["groups"][0]
    root = plan.folder
    usage_path = root / "调用用量.csv"
    usage = {}
    if usage_path.exists():
        # 只复核较早阶段时，保留已经完成的后续阶段用量。
        with usage_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                usage[row["阶段"], row["模型"], row["Skill来源"]] = row

    def log_usage(stage, role, records, skill_from=""):
        # 每次均从逐题记录重算，重试用量计入，断点续跑不重复累加。
        tokens = base.usage_summary(records)
        spec = plan.models[role]
        usage[stage, spec["model"], skill_from] = {
            "阶段": stage, "模型": spec["model"], "请求思考档位": requested_effort(spec),
            "Skill来源": skill_from, "调用次数": tokens["call_count"],
            "输入Token": tokens["input_tokens"], "缓存命中Token": tokens["cached_input_tokens"],
            "输出Token": tokens["output_tokens"], "缺用量次数": tokens["missing_usage"],
        }
        sql.save_csv(usage_path, list(usage.values()))

    def solve(stage, role, folder, ids, skill="", *, feedback=False, skill_from=""):
        # 公共训练题和验证题都由买方回答，但两批的题号、目录和用途严格分开。
        schedule = {"validation": ids if role == BUYER else []}
        local = replace(plan, manifest={**plan.manifest, "schedule": schedule})
        rows = sql.solve(local, gateway, root / folder, role, ids, skill, workers,
                         feedback=feedback, feedback_grader_cls=CaseFeedbackGrader)
        log_usage(stage, role, rows, skill_from)
        return rows

    ids = [qid for batch in group["rounds"] for qid in batch]
    common = solve("公共训练", BUYER, "公共训练", ids, feedback=True)
    errors = training_cases(plan, common)
    batches = balanced_error_batches(list(errors), 5)
    sql.freeze(root / "公共训练.sha256", base.fingerprint(common))
    feedback = {
        "model": BUYER_MODEL, "total": len(common), "correct": len(common) - len(errors),
        "wrong": len(errors), "round_sizes": [len(batch) for batch in batches],
        "batches": batches,
        "feedback": [
            {"round": number, "question_id": qid, **errors[qid]}
            for number, batch in enumerate(batches, 1) for qid in batch
        ],
    }
    sql.freeze(root / "公共错题反馈.json", json.dumps(feedback, ensure_ascii=False, indent=2) + "\n")
    if through == "feedback":
        return feedback

    arm = replace(plan, manifest={**plan.manifest, "schedule": group})
    skills, summaries = {}, {}
    for cid in plan.clients:
        folder = root / "Skills" / cid
        # 五端共用同一组冻结错题分批；每端只结合自己的上一版 Skill。
        skill, edits, cuts = reflect_balanced(arm, gateway, cid, folder, errors, batches)
        if not skill:
            raise ValueError(f"{cid} 未生成有效 Skill")
        skills[cid] = skill
        revisions = [base.read_json(p) for p in sorted(folder.glob("r*/*.json"))]
        log_usage("反思与精简", cid, revisions)
        summaries[cid] = {
            "客户端": cid, "模型": plan.models[cid]["model"],
            "请求思考档位": requested_effort(plan.models[cid]),
            "共同错题数": len(errors), "正文Token": sql.count_skill_tokens(skill),
            "精简次数": edits, "保留完整行次数": cuts, "技能SHA256": base.digest(skill),
        }
        sql.save_csv(root / "Skill汇总.csv", list(summaries.values()))
    if through == "reflect":
        return list(summaries.values())

    validation = group["validation"]
    baseline = solve_evaluation(plan, gateway, root / "验证/基线", validation, "", workers)
    log_usage("无Skill基线", BUYER, baseline)
    sql.freeze(root / "验证/基线.sha256", base.fingerprint(baseline))
    results = []
    for cid, skill in skills.items():
        rows = solve_evaluation(
            plan, gateway, root / "验证" / cid, validation, skill, workers
        )
        log_usage("带Skill验证", BUYER, rows, plan.models[cid]["model"])
        scores = sql.paired(baseline, rows)
        results.append({
            **summaries[cid], "验证模型": BUYER_MODEL, **scores,
            "无Skill准确率": scores["基线答对"] / len(validation),
            "带Skill准确率": scores["带技能答对"] / len(validation),
            "增益(百分点)": round(100 * scores["R"], 6),
            "基线截断数": sum(bool(r.get("request_failed")) for r in baseline),
            "基线超时数": sum(bool(r.get("timed_out")) for r in baseline),
            "带技能截断数": sum(bool(r.get("request_failed")) for r in rows),
            "带技能超时数": sum(bool(r.get("timed_out")) for r in rows),
        })
        sql.save_csv(root / "客户端汇总.csv", results)
        print(f"{cid}  R={scores['R']:+.2%}", flush=True)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="正式调用模型并写入独立记录，涉及费用")
    parser.add_argument("--through", choices=STAGES, default="evaluate",
                        help="执行至公共反馈、五端反思或最终验证为止，默认最终验证")
    args = parser.parse_args(argv)
    plan = build_plan(sql.prepare())
    preview(plan, args.through)
    if not args.live:
        print("仅离线预览，未读取密钥、未调用模型、未写实验记录。")
        return
    from src.common.model_client import TrainingGateway
    sql.count_skill_tokens("")
    roles = [*plan.clients, BUYER]
    gateway = TrainingGateway([plan.models[r] for r in roles], 300, ROOT / ".env")
    sql.check_run(plan, True)
    run(plan, gateway, 1, args.through)
    print(f"已完成至 {args.through}，记录目录 {plan.folder}")


if __name__ == "__main__":
    main()
