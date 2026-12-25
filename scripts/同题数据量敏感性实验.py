"""同题数据量敏感性实验。旧批次及其脚本保持独立。

默认仅核对题单并预览，不读密钥、不写记录、不调用模型。
  python -B scripts/同题数据量敏感性实验.py --show-prompts
  python -B scripts/同题数据量敏感性实验.py --clients 1 4 6 --show-questions

正式运行须同时指定 --clients、--stage 和 --live。每档独立从空白 Skill 训练五轮。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import 数据量敏感性实验 as base
from src.client.assessment.model import ModelError
from src.client.training.sqlite_grader import SQLiteGrader
from src.common.parameters import ROUND_SIZES, ROUNDS_PER_SEGMENT
from src.common.skill_tokens import (
    SKILL_MAX_TOKENS,
    SKILL_TOKEN_BASIS,
    count_skill_tokens,
    normalize_skill,
    skill_token_record,
)

ROOT = base.ROOT
SCHEDULE = ROOT / "configs/同题数据量题单.json"
PROMPTS = ROOT / "prompts/同题数据量实验"
OUTPUT = ROOT / "records/同题数据量敏感性实验"
# 锁定题号和次序、题面和参考答案、作答时实际看到的建表语句。跨批次也不允许漂移。
SCHEDULE_SHA = "d60d11ae60122b24d309a88c5c8b290ab71cef2309ad176a25b66d0ec8db0455"
QUESTIONS_SHA = "8345871ebe0c8262360d3a758e3cab310f332fe4b31441e99d0225596efcd2ab"
SCHEMAS_SHA = "2ebd5ac783cce27933f5b5d44d3327822ba2da7f5a438152a1105e2c4e386ecb"
TARGET = 1900
MAX_EDITS = 2
EMPTY_RETRIES = 2
VALIDATION_SIZE = 200
GRADING = {"timeout_seconds": 120, "max_rows": 1_000_000}
CLIENT_PARALLELISM = 2


def execution_order(clients, specs):
    """普通客户端按编号先跑，DeepSeek 客户端排到最后。"""
    normal = [cid for cid in clients if not specs[cid]["model"].lower().startswith("deepseek")]
    deepseek = [cid for cid in clients if specs[cid]["model"].lower().startswith("deepseek")]
    return normal + deepseek


def check_schedule(schedule):
    blocks, validation = schedule["rounds"], schedule["validation"]
    if (
        ROUND_SIZES != (5, 10, 15, 20, 25, 30)
        or len(blocks) != ROUNDS_PER_SEGMENT
        or any(len(block) != max(ROUND_SIZES) for block in blocks)
        or len(validation) != VALIDATION_SIZE
    ):
        raise ValueError("要求五轮，每轮 30 题，验证集 200 题")
    ids = [qid for block in blocks for qid in block] + validation
    if len(set(ids)) != len(ids):
        raise ValueError("训练轮次内、轮次间或训练与验证之间有重复题号")
    if base.fingerprint(schedule) != SCHEDULE_SHA:
        raise ValueError("冻结题单的题号、顺序或种子发生变化")


def load_questions(schedule):
    """按冻结题号从完整训练池和备用池分别取数。选了哪些客户端不会影响此函数。"""
    check_schedule(schedule)
    split = base.read_json(base.DATA / "bird23_split_manifest.json")
    train_ids = [qid for block in schedule["rounds"] for qid in block]
    val_ids = schedule["validation"]

    def select(entries, ids):
        wanted, found = set(ids), {}
        for entry in entries:
            path = base.DATA / entry["path"]
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"题库文件与原划分清单不符 {path}")
            for line in raw.decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = row["question_id"]
                if qid in wanted:
                    if qid in found:
                        raise ValueError(f"题号重复 {qid}")
                    found[qid] = row
        if wanted != found.keys():
            raise ValueError(f"题库缺题 {sorted(wanted - found.keys())}")
        return [found[qid] for qid in ids]

    train = select(split["clients"], train_ids)
    validation = select([split["unassigned"]], val_ids)
    if base.fingerprint([train, validation]) != QUESTIONS_SHA:
        raise ValueError("题目内容、补充说明或参考 SQL 发生变化")
    questions = {q["question_id"]: q for q in train + validation}
    schemas = {}
    for db in sorted({q["db_id"] for q in questions.values()}):
        folder = base.DB_ROOT / db
        if not (folder / f"{db}.sqlite").is_file():
            raise FileNotFoundError(f"缺少 SQLite 数据库 {db}")
        schemas[db] = (folder / "schema.sql").read_text(encoding="utf-8")
    if base.fingerprint({db: base.digest(s) for db, s in schemas.items()}) != SCHEMAS_SHA:
        raise ValueError("数据库结构与冻结题单不一致")
    return questions, schemas


@dataclass
class Plan:
    folder: Path
    manifest: dict
    models: dict
    questions: dict
    schemas: dict
    allow_over_limit_after_edits: bool = False
    # SQL 能力评估可交换客户端与评测方，旧题量实验仍沿用 Step-5 和原输出上限。
    evaluation_role: str = "step-5"
    train_limit: int = base.TRAIN_LIMIT
    reflect_limit: int = base.REFLECT_LIMIT

    def answer_limit(self, role):
        return base.STEP_LIMIT if role == self.evaluation_role else self.train_limit

    @property
    def clients(self):
        return self.manifest["clients"]

    def batches(self, size):
        if size not in ROUND_SIZES:
            raise ValueError(f"题量档无效 {size}")
        return [block[:size] for block in self.manifest["schedule"]["rounds"]]

    def arm(self, cid, size):
        return self.folder / "train" / cid / f"d{size:02}"


def make_plan(clients=None):
    specs = yaml.safe_load((ROOT / "configs/clients/client_config.yaml").read_text("utf-8"))[
        "clients"
    ]
    server = yaml.safe_load((ROOT / "configs/server/server_config.yaml").read_text("utf-8"))[
        "server"
    ]
    if clients is None:
        clients = list(specs)
    if not clients or len(set(clients)) != len(clients) or not set(clients) <= specs.keys():
        raise ValueError("客户端编号为空、重复或未配置")
    clients = sorted(clients, key=lambda cid: int(cid.split("_")[1]))
    if server["model"] != "step-5":
        raise ValueError("评测端必须为 step-5")
    models = {
        "step-5": {
            **server,
            "temperature": 0,
            "extra_body": {
                **server.get("extra_body", {}),
                "reasoning_effort": "low",
            },
        }
    }
    with base.PRICES.open(encoding="utf-8-sig", newline="") as f:
        rates = {row["客户端"]: row for row in csv.DictReader(f)}
    prices = {}
    for cid in clients:
        spec = specs[cid]
        models[cid] = {
            k: spec[k] for k in ("model", "base_url", "api_key_env", "extra_body") if k in spec
        }
        models[cid]["temperature"] = 0
        if rates.get(cid, {}).get("模型") != spec["model"]:
            raise ValueError(f"价格表与 {cid} 的模型不符")
        prices[cid] = [
            float(rates[cid][k + "单价_元每百万token"]) for k in ("输入", "输出", "缓存命中")
        ]

    schedule = base.read_json(SCHEDULE)
    questions, schemas = load_questions(schedule)
    prompts = {
        k: (PROMPTS / f"{k}.md").read_text("utf-8").strip() for k in ("作答", "反思", "精简")
    }
    if not all(prompts.values()):
        raise ValueError("提示词为空")
    manifest = {
        "protocol": "shared-sql-v1",
        "clients": clients,
        "sizes": list(ROUND_SIZES),
        "execution": {
            "order": execution_order(clients, specs),
            "client_parallelism": CLIENT_PARALLELISM,
            "evaluation_overlap": True,
        },
        "schedule": schedule,
        "schedule_sha256": SCHEDULE_SHA,
        "questions_sha256": QUESTIONS_SHA,
        "schemas_sha256": SCHEMAS_SHA,
        "models": {key: spec["model"] for key, spec in models.items()},
        "settings_sha256": base.fingerprint(models),
        "prices": prices,
        "prompts": prompts,
        "grading": GRADING,
        "limits": {
            "target": TARGET,
            "max": SKILL_MAX_TOKENS,
            "basis": SKILL_TOKEN_BASIS,
            "edits": MAX_EDITS,
            "empty_retries": EMPTY_RETRIES,
            "train": base.TRAIN_LIMIT,
            "reflect": base.REFLECT_LIMIT,
            "evaluate": base.STEP_LIMIT,
            "hard": base.HARD_LIMIT,
        },
        "evaluation": {"model": "step-5", "temperature": 0, "reasoning_effort": "low"},
    }
    return Plan(OUTPUT / ("-".join(clients) + "_seed42"), manifest, models, questions, schemas)


def messages(plan, kind, data):
    return [
        {"role": "system", "content": plan.manifest["prompts"][kind]},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
    ]


def answer_messages(plan, qid, skill):
    q = plan.questions[qid]
    # 不把整条题库记录传给作答模型。验证参考答案只留在本地判分器。
    return messages(
        plan,
        "作答",
        {
            "question": q["question"],
            "evidence": q.get("evidence", ""),
            "schema": plan.schemas[q["db_id"]],
            "skill": skill,
        },
    )


def request(path, plan, gateway, role, prompt, limit, decode):
    """空回复在原题、原提示下重试。接口用量由共用请求函数逐次保留。"""
    for retry in range(EMPTY_RETRIES + 1):
        try:
            return base.request(path, plan, gateway, role, prompt, limit, decode)
        except RuntimeError as exc:
            cause = exc.__cause__
            if (
                retry == EMPTY_RETRIES
                or not isinstance(cause, ModelError)
                or str(cause) != "模型返回空内容"
            ):
                raise
            time.sleep(2**retry)


def answer(plan, gateway, role, folder, qid, skill, *, grader=None):
    if (role == plan.evaluation_role) != (qid in plan.manifest["schedule"]["validation"]):
        raise ValueError("作答角色与训练或验证题单不符")
    path = folder / f"{qid}.json"
    limit = plan.answer_limit(role)

    def decode(text, usage):
        sql = text.strip()
        if sql.startswith("```") and sql.endswith("```"):
            sql = "\n".join(sql.splitlines()[1:-1]).strip()
        return {"question_id": qid, "skill_sha256": base.digest(skill), "sql": sql}

    # 先保存模型输出再判分。本地超时后只重试判分，不重复购买答案。
    try:
        record = request(path, plan, gateway, role, answer_messages(plan, qid, skill), limit, decode)
    except RuntimeError as exc:
        cause = exc.__cause__
        if not isinstance(cause, ModelError) or str(cause) != "模型输出被截断":
            raise
        previous = base.read_json(path) if path.exists() else {}
        record = {
            "model": plan.models[role]["model"],
            "request_sha256": base.fingerprint(
                [plan.models[role], answer_messages(plan, qid, skill), limit]
            ),
            "attempts": [],
            **previous,
            "question_id": qid,
            "skill_sha256": base.digest(skill),
            "sql": "",
            "is_correct": False,
            "execution_error": "模型输出被截断",
            "request_failed": True,
            "completed": True,
        }
        base.save(path, record)
    if record["question_id"] != qid or record["skill_sha256"] != base.digest(skill):
        raise ValueError(f"答题记录与题单或输入 Skill 不符 {path}")
    if "is_correct" not in record:
        judge = grader if grader is not None else SQLiteGrader(**GRADING)
        result = judge.grade(plan.questions[qid], record["sql"], base.DB_ROOT)
        error = result.grader_error
        if error and error.startswith("参考 SQL"):
            raise RuntimeError(f"本地判分未完成，未记错、未换题，修复后可续跑 {path}，{error}")
        record.update(is_correct=result.is_correct, execution_error=error)
        base.save(path, record)
    return record


def reflection_messages(plan, number, skill, answers):
    if not 1 <= number <= ROUNDS_PER_SEGMENT or (
        [a["question_id"] for a in answers] != plan.batches(len(answers))[number - 1]
    ):
        raise ValueError("只允许按顺序反思本轮训练原题")
    examples = []
    for a in answers:
        q = plan.questions[a["question_id"]]
        examples.append(
            {
                "question": q["question"],
                "evidence": q.get("evidence", ""),
                "prediction": a["sql"],
                "reference": q["SQL"],
                "correct": a["is_correct"],
                "execution_error": a["execution_error"],
            }
        )
    return messages(
        plan,
        "反思",
        {
            "round": number,
            "rounds": ROUNDS_PER_SEGMENT,
            "skill": skill,
            "skill_tokens": count_skill_tokens(skill),
            "questions": examples,
        },
    )


def revise(plan, gateway, cid, folder, number, skill, answers):
    prompt = reflection_messages(plan, number, skill, answers)
    return revise_from_prompt(plan, gateway, cid, folder, skill, answers, prompt)


def revise_from_prompt(plan, gateway, cid, folder, skill, answers, prompt):
    """复用 Skill 校验及精简逻辑，反思消息由各实验独立构造。"""
    records = []
    for edit in range(MAX_EDITS + 1):
        path = folder / ("reflection.json" if not edit else f"edit_{edit}.json")

        def decode(text, usage):
            normalized = normalize_skill(text)
            if "request was rejected" in normalized.lower() and "high risk" in normalized.lower():
                raise ValueError("模型拒绝生成 Skill，按失败请求保留并重试")
            if normalized == "KEEP" and (edit or not skill):
                raise ValueError("首次反思和超长精简必须给出完整正文")
            result = base.check_revision(text, usage, skill, answers)
            if (
                result["skill_over_limit"]
                and edit == MAX_EDITS
                and not plan.allow_over_limit_after_edits
            ):
                raise base.SkillTooLong(result, usage.output_tokens)
            return result

        record = request(path, plan, gateway, cid, prompt, plan.reflect_limit, decode)
        base.verify_skill(
            record,
            record["skill"],
            path,
            allow_over_limit=edit < MAX_EDITS or plan.allow_over_limit_after_edits,
        )
        if not record["skill"] or record["question_ids"] != [a["question_id"] for a in answers]:
            raise ValueError(f"反思题单不符或 Skill 为空 {path}")
        records.append(record)
        if not record["skill_over_limit"]:
            return records
        prompt = messages(
            plan,
            "精简",
            {
                "skill": record["skill"],
                "skill_tokens": record["skill_tokens"],
                "target_tokens": TARGET,
                "max_tokens": SKILL_MAX_TOKENS,
            },
        )
    if plan.allow_over_limit_after_edits:
        return records
    raise ValueError(f"本轮 Skill 仍超限，未进入下一轮 {folder}")


def check_answers(plan, role, answers, expected, skill):
    if [a["question_id"] for a in answers] != expected:
        raise ValueError("作答题号或顺序与计划不符")
    limit = plan.answer_limit(role)
    for a, qid in zip(answers, expected):
        signature = base.fingerprint([plan.models[role], answer_messages(plan, qid, skill), limit])
        if (
            a.get("request_sha256") != signature
            or a["skill_sha256"] != base.digest(skill)
            or not a.get("completed")
            or not isinstance(a.get("is_correct"), bool)
        ):
            raise ValueError(f"{role} 题目 {qid} 的请求、输入 Skill 或判分状态不符")


def train_arm(plan, gateway, cid, size):
    folder = plan.arm(cid, size)
    skill = ""
    records, history = [], []
    base.write_text(folder / "v0.md", skill)
    for number, ids in enumerate(plan.batches(size), 1):
        directory = folder / f"round_{number}"
        answers = [answer(plan, gateway, cid, directory, qid, skill) for qid in ids]
        check_answers(plan, cid, answers, ids, skill)
        revisions = revise(plan, gateway, cid, directory, number, skill, answers)
        records.extend(answers + revisions)
        skill = revisions[-1]["skill"]
        base.write_text(folder / f"v{number}.md", skill)
        history.append(
            {
                "question_ids": [a["question_id"] for a in answers],
                "skill_sha256": base.digest(skill),
                "skill_tokens": count_skill_tokens(skill),
                "draft_tokens": revisions[0]["skill_tokens"],
                "edits": len(revisions) - 1,
            }
        )
        print(
            f"{cid} 每轮 {size} 题，第 {number} 轮完成，正文 {history[-1]['skill_tokens']} token",
            flush=True,
        )
    base.save(
        folder / "summary.json",
        {
            "client": cid,
            "model": plan.models[cid]["model"],
            "size": size,
            "plan_sha256": base.fingerprint(plan.manifest),
            "rounds": history,
            "training_questions": size * ROUNDS_PER_SEGMENT,
            "skill_sha256": base.digest(skill),
            **skill_token_record(skill),
            "train_usage": base.usage_summary(records, plan.manifest["prices"][cid]),
        },
    )


def read_arms(plan, clients=None, sizes=None):
    """发出首个 Step-5 请求前，逐轮核对实际作答、反思及保存的 Skill。"""
    selected = list(clients) if clients is not None else list(plan.clients)
    selected_sizes = list(sizes) if sizes is not None else list(ROUND_SIZES)
    if not set(selected) <= set(plan.clients) or not set(selected_sizes) <= set(ROUND_SIZES):
        raise ValueError("只能核对本批次客户端和题量档")
    arms = []
    for cid in selected:
        for size in selected_sizes:
            folder = plan.arm(cid, size)
            summary = base.read_json(folder / "summary.json")
            batches = plan.batches(size)
            if (
                summary["client"] != cid
                or summary["size"] != size
                or summary["model"] != plan.models[cid]["model"]
                or summary.get("plan_sha256") != base.fingerprint(plan.manifest)
                or [r["question_ids"] for r in summary["rounds"]] != batches
            ):
                raise ValueError(f"实际训练题单或配置与计划不符 {folder}")
            skill = ""
            for number, row in enumerate(summary["rounds"], 1):
                directory = folder / f"round_{number}"
                ids = row["question_ids"]
                answers = [base.read_json(directory / f"{qid}.json") for qid in ids]
                check_answers(plan, cid, answers, ids, skill)
                skill = (folder / f"v{number}.md").read_text("utf-8")
                if "request was rejected" in skill.lower() and "high risk" in skill.lower():
                    raise ValueError(f"Skill 是模型拒绝文本，不能评测 {directory}")
                edits = row["edits"]
                path = directory / (f"edit_{edits}.json" if edits else "reflection.json")
                revision = base.read_json(path)
                if (
                    not skill
                    or not revision.get("completed")
                    or revision["question_ids"] != ids
                    or revision["skill"] != skill
                    or row["skill_sha256"] != base.digest(skill)
                ):
                    raise ValueError(f"反思记录与实际训练题目或 Skill 不一致 {directory}")
                base.verify_skill(
                    revision,
                    skill,
                    path,
                    allow_over_limit=plan.allow_over_limit_after_edits,
                )
            base.verify_skill(
                summary,
                skill,
                folder,
                allow_over_limit=plan.allow_over_limit_after_edits,
            )
            arms.append((summary, skill))
    return arms


def evaluate(plan, gateway, arms, workers):
    ids = plan.manifest["schedule"]["validation"]
    summary_path = plan.folder / "汇总.csv"
    previous_rows = []
    if summary_path.exists():
        with summary_path.open(encoding="utf-8-sig", newline="") as f:
            previous_rows = list(csv.DictReader(f))
    rows_by_key = {
        (row["客户端"], int(row["每轮题量"])): row for row in previous_rows
    }
    if len(rows_by_key) != len(previous_rows):
        raise ValueError("现有汇总表存在重复客户端或题量档")
    for summary, skill in arms:
        cid, size = summary["client"], summary["size"]
        directory = plan.folder / "evaluation" / f"{cid}_d{size:02}"

        def solve(qid):
            try:
                return answer(plan, gateway, "step-5", directory, qid, skill)
            except Exception as exc:
                path = directory / f"{qid}.json"
                record = base.read_json(path) if path.exists() else {
                    "question_id": qid,
                    "skill_sha256": base.digest(skill),
                    "completed": False,
                    "attempts": [],
                }
                record["technical_error"] = str(exc)
                if path.exists():
                    base.save(path, record)
                return record

        for retry_round in range(3):
            answers_by_id = {}
            logged_batches = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                # 一次提交全部题；用完成回调消费结果，快题返回后立即补位。
                # 只增加线程利用率，不改变最大并发数、请求签名或题序。
                futures = {pool.submit(solve, qid): qid for qid in ids}
                for future in as_completed(futures):
                    qid = futures[future]
                    answers_by_id[qid] = future.result()
                    graded = sum(
                        bool(record.get("completed")) and isinstance(record.get("is_correct"), bool)
                        for record in answers_by_id.values()
                    )
                    while graded // 25 > logged_batches:
                        logged_batches += 1
                        print(
                            f"Step-5 {cid} 每轮 {size} 题，已判分 {logged_batches * 25}/{len(ids)}",
                            flush=True,
                        )
            answers = [answers_by_id[qid] for qid in ids]
            incomplete = [
                qid
                for qid, record in zip(ids, answers)
                if not record.get("completed") or not isinstance(record.get("is_correct"), bool)
            ]
            if not incomplete:
                break
            if retry_round < 2:
                print(
                    f"Step-5 {cid} 每轮 {size} 题有 {len(incomplete)} 题技术故障，保留进度后补齐",
                    flush=True,
                )
                time.sleep(5 * (retry_round + 1))
        if incomplete:
            raise RuntimeError(f"Step-5 评测仍有技术故障，未改分母，可续跑 {directory}")
        check_answers(plan, "step-5", answers, ids, skill)
        correct = sum(a["is_correct"] for a in answers)
        usage = base.usage_summary(answers)
        base.save(
            directory / "summary.json",
            {
                "question_ids": ids,
                "skill_sha256": base.digest(skill),
                "model": "step-5",
                "correct": correct,
                "total": len(ids),
                "usage": usage,
            },
        )
        row = {
            "客户端": cid,
            "生成模型": summary["model"],
            "每轮题量": size,
            "累计训练题数": summary["training_questions"],
            "Skill正文Token": summary["skill_tokens"],
            "精简次数": sum(r["edits"] for r in summary["rounds"]),
            "验证模型": "step-5",
            "验证题数": len(ids),
            "正确题数": correct,
            "执行正确率(%)": 100 * correct / len(ids),
            "训练估算费用(元)": summary["train_usage"]["estimated_cny"],
            "训练题单_SHA256": base.fingerprint(plan.batches(size)),
            "验证题单_SHA256": base.fingerprint(ids),
            "Skill_SHA256": base.digest(skill),
        }
        rows_by_key[(cid, size)] = row
        rows = sorted(
            rows_by_key.values(),
            key=lambda item: (int(item["客户端"].split("_")[1]), int(item["每轮题量"])),
        )
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        base.write_text(summary_path, "\ufeff" + buffer.getvalue())
        print(f"{cid} 每轮 {size} 题，Step-5 答对 {correct}/{len(ids)}", flush=True)


def train_client(plan, gateway, cid, on_arm=None):
    """一个客户端的六档依次训练，档与档之间不共享 Skill。"""
    for size in ROUND_SIZES:
        train_arm(plan, gateway, cid, size)
        if on_arm is not None:
            on_arm(cid, size)


def run_pipeline(plan, gateway, workers, immediate_clients=()):
    """两端并行训练，Step-5 在独立队列评测，不占训练线程。"""
    order = plan.manifest["execution"]["order"]
    width = plan.manifest["execution"]["client_parallelism"]
    immediate = set(immediate_clients)
    if not immediate <= set(plan.clients):
        raise ValueError("即时评测客户端不在本批次中")
    batches = [order[i : i + width] for i in range(0, len(order), width)]
    evaluation_futures = []
    with ThreadPoolExecutor(max_workers=width) as train_pool:
        with ThreadPoolExecutor(max_workers=1) as eval_pool:

            def submit_evaluation(arms):
                if arms:
                    evaluation_futures.append(
                        eval_pool.submit(evaluate, plan, gateway, arms, workers)
                    )

            def train_one(cid):
                def on_arm(_cid, size):
                    arms = read_arms(plan, clients=[_cid], sizes=[size])
                    print(f"{_cid} 每轮 {size} 题完成，已加入 Step-5 即时评测", flush=True)
                    submit_evaluation(arms)

                train_client(
                    plan,
                    gateway,
                    cid,
                    on_arm=on_arm if cid in immediate else None,
                )

            for number, batch in enumerate(batches, 1):
                print(f"开始第 {number} 批训练 {', '.join(batch)}", flush=True)
                futures = {cid: train_pool.submit(train_one, cid) for cid in batch}
                for cid in batch:
                    futures[cid].result()
                normal = [cid for cid in batch if cid not in immediate]
                if normal:
                    submit_evaluation(read_arms(plan, clients=normal))
                print(f"第 {number} 批训练完成并已核验 {', '.join(batch)}", flush=True)
            for future in evaluation_futures:
                future.result()


def preview(plan, show_questions, show_prompts):
    print("客户端", ", ".join(f"{cid} ({plan.models[cid]['model']})" for cid in plan.clients))
    print("流水线顺序", " → ".join(plan.manifest["execution"]["order"]))
    print("所有客户端共用下列题单，六档分别按行取前 5、10、15、20、25、30 题。")
    for i, block in enumerate(plan.batches(max(ROUND_SIZES)), 1):
        print(
            f"第 {i} 轮", " | ".join(" ".join(map(str, block[j : j + 5])) for j in range(0, 30, 5))
        )
        if show_questions:
            for qid in block:
                q = plan.questions[qid]
                print(f"  {qid} [{q['db_id']}] {q['question']}\n    {q.get('evidence', '')}")
    print(f"题单 SHA256 {SCHEDULE_SHA}")
    print(
        f"每档空白起步，训练 {ROUNDS_PER_SEGMENT} 轮，正文目标 {TARGET}，上限 {SKILL_MAX_TOKENS} token。"
    )
    if plan.allow_over_limit_after_edits:
        print("长度策略：两次精简后仍超长也保存实际长度并继续。")
    print(
        f"共 {len(plan.clients) * len(ROUND_SIZES)} 份最终 Skill，Step-5 每份验证 {VALIDATION_SIZE} 题。"
    )
    if show_prompts:
        for name, prompt in plan.manifest["prompts"].items():
            print(f"\n【{name}】\n{prompt}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--clients", nargs="+", type=base.client_id, help="客户端编号，预览时默认全部"
    )
    parser.add_argument(
        "--stage", choices=("train", "evaluate", "all"), help="训练、验证或依次执行"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3, help="Step-5 并发数")
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="两个客户端并行训练，Step-5 与下一批训练重叠执行",
    )
    parser.add_argument(
        "--immediate-client",
        action="append",
        type=base.client_id,
        default=[],
        help="该客户端每完成一档就立即交给 Step-5 评测，可重复指定",
    )
    parser.add_argument(
        "--allow-overlimit-after-edits",
        action="store_true",
        help="两次精简后仍超长也保存实际长度并继续",
    )
    parser.add_argument("--show-questions", action="store_true", help="只读展示训练题面和补充说明")
    parser.add_argument("--show-prompts", action="store_true", help="只读展示提示词")
    parser.add_argument("--live", action="store_true", help="正式请求模型并保存结果，会产生费用")
    args = parser.parse_args(argv)
    if args.live and (
        not args.clients or not args.stage or args.show_prompts or args.show_questions
    ):
        parser.error("正式运行须指定 --clients 和 --stage，不能与只读展示选项混用")
    if args.pipeline and args.stage != "all":
        parser.error("--pipeline 只能与 --stage all 同用")
    if args.immediate_client and not args.pipeline:
        parser.error("--immediate-client 只能与 --pipeline 同用")
    plan = make_plan(args.clients)
    if (
        len(set(args.immediate_client)) != len(args.immediate_client)
        or not set(args.immediate_client) <= set(plan.clients)
    ):
        parser.error("即时评测客户端重复或不在本批次中")
    policy_path = plan.folder / "长度策略.json"
    if policy_path.exists():
        plan.allow_over_limit_after_edits = base.read_json(policy_path)["allow_over_limit_after_edits"]
    elif args.allow_overlimit_after_edits:
        plan.allow_over_limit_after_edits = True
    if args.allow_overlimit_after_edits and policy_path.exists():
        if not plan.allow_over_limit_after_edits:
            parser.error("本批次已记录不允许超长，不能静默修改长度策略")
    preview(plan, args.show_questions, args.show_prompts)
    if not args.live:
        print("仅预览，没有调用模型或写入实验记录。")
        return

    path = plan.folder / "manifest.json"
    if path.exists():
        if base.read_json(path) != plan.manifest:
            parser.error("批次题单、配置或提示词已变化，拒绝混用旧记录")
    elif args.stage == "evaluate" or (plan.folder.exists() and any(plan.folder.iterdir())):
        parser.error("缺少本批次训练清单，拒绝评测或覆盖记录")

    from src.common.model_client import TrainingGateway

    count_skill_tokens("")
    roles = [] if args.stage == "evaluate" else list(plan.clients)
    if args.stage != "train":
        roles.append("step-5")
    gateway = TrainingGateway([plan.models[role] for role in roles], 120, ROOT / ".env")
    if not path.exists():
        base.save(path, plan.manifest)
    if not policy_path.exists():
        base.save(
            policy_path,
            {"allow_over_limit_after_edits": plan.allow_over_limit_after_edits},
        )
    if args.pipeline:
        run_pipeline(plan, gateway, args.workers, args.immediate_client)
        return
    if args.stage != "evaluate":
        for cid in plan.clients:
            for size in ROUND_SIZES:
                train_arm(plan, gateway, cid, size)
    if args.stage != "train":
        evaluate(plan, gateway, read_arms(plan), args.workers)


if __name__ == "__main__":
    main()
