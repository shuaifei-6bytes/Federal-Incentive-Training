"""两个入口共用的题单、模型请求、逐题判分和断点记录。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sqlite3
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import yaml

from src.client.assessment.model import ModelError
from src.client.training.runner import GradeResult
from src.client.training.sqlite_grader import SQLiteGrader
from src.common.model_client import TrainingGateway
from src.common.skill_tokens import (
    SKILL_MAX_TOKENS, SKILL_TOKEN_BASIS, count_skill_tokens, normalize_skill,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset/评估数据集"
DB = ROOT / "dataset/databases"
PROMPTS = ROOT / "prompts/评估实验提示词"
OUTPUT = ROOT / "records/质量评估实验"
MAX_TOKENS = 16384   # 项目 ChatModel 的生成预算，包含推理和最终回复
QUESTION_SECONDS = 120
ROUNDS, BATCH, TEST_SIZE = 10, 10, 200
CLIENTS = {
    "client_1": "step-5",
    "client_2": "DeepSeek-V4.1-Flash-1214",
    "client_3": "MiniMax-M4",
    "client_4": "MiMo-V2.6-Pro",
    "client_5": "glm-5.3-flash",
    "client_6": "GLM-5.4",
    "client_7": "Hy4-Flash",
    "client_8": "Hy4",
}


def digest(value):
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, text):
    """同一目录内原子替换，意外中断不会留下半份正式记录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="")
    tmp.replace(path)


def save(path, value):
    write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def save_csv(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(path, "\ufeff" + buf.getvalue())


def read_split(name, size):
    def lines(path):
        return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]

    inputs = lines(DATA / f"{name}题.jsonl")
    keys = lines(DATA / "本地判分" / f"{name}答案.jsonl")
    if len(inputs) != size or len(keys) != size:
        raise ValueError(f"{name}题和答案各需 {size} 条")
    rows = []
    for i, (q, key) in enumerate(zip(inputs, keys), 1):
        expected = dict(index=i, question_id=q["question_id"], db_id=q["db_id"])
        if name == "训练":
            expected.update(round=(i-1)//BATCH + 1, position=(i-1)%BATCH + 1)
        if any(q.get(k) != v or key.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{name}第 {i} 题的顺序、轮次或答案索引不符")
        if ("SQL" in q or not q["question"].strip() or not q["schema"].strip()
                or not isinstance(q["evidence"], str) or not key["SQL"].strip()):
            raise ValueError(f"{name}第 {i} 题的输入或答案异常")
        db = q["db_id"]
        if not re.fullmatch(r"\w+", db) or not (DB / db / f"{db}.sqlite").is_file():
            raise ValueError(f"缺少数据库 {db}")
        rows.append({**q, "SQL": key["SQL"]})
    return rows


def spec(source, expected, *, server=False):
    if source["model"].casefold() != expected.casefold():
        raise ValueError(f"核对模型配置，预期 {expected}，实际 {source['model']}")
    effort = "low" if expected == "GLM-5.4" else "medium"
    # GLM-5.3-Flash 沿用本项目接入端的嵌套写法。评测端沿用服务器接口。
    opts = {"reasoning": {"effort": effort}} if expected == "glm-5.3-flash" else {
        "reasoning_effort": effort}
    if not server:
        opts["thinking"] = {"type": "enabled"}
    return {k: source[k] for k in ("model", "base_url", "api_key_env")} | {
        "temperature": 0, "extra_body": opts}


class Plan:
    def __init__(self, run_id="default"):
        if not re.fullmatch(r"[\w-]+", run_id):
            raise ValueError("批次名仅支持汉字、字母、数字、下划线和短横线")
        self.folder = OUTPUT / run_id
        self.train = read_split("训练", ROUNDS * BATCH)
        self.test = read_split("测试", TEST_SIZE)
        rows = self.train + self.test
        for field in ("question_id", "question", "SQL"):
            if len({" ".join(str(q[field]).casefold().split()) for q in rows}) != len(rows):
                raise ValueError(f"题单中存在重复 {field}")
        if {q["db_id"] for q in self.train} & {q["db_id"] for q in self.test}:
            raise ValueError("训练和测试数据库存在交集")
        self.work, self.reflect = [
            (PROMPTS / f"{name}.md").read_text("utf-8-sig").strip() for name in ("训练", "反思")]
        if not self.work or not self.reflect or SKILL_MAX_TOKENS != 2000:
            raise ValueError("请检查提示词和项目的 2000 token 正文上限")
        clients = yaml.safe_load((ROOT / "configs/clients/client_config.yaml").read_bytes())["clients"]
        server = yaml.safe_load((ROOT / "configs/server/server_config.yaml").read_bytes())["server"]
        self.models = {cid: spec(clients[cid], model) for cid, model in CLIENTS.items()}
        self.models["server"] = spec(server, "step-5", server=True)
        # 评测模型独立记录，不改变正在运行的训练批次签名。
        self.eval_model = spec(clients["client_7"], "Hy4-Flash", server=True)
        self.manifest = {
            "protocol": "sql-skill-10x10-v1", "models": self.models,
            "max_tokens": MAX_TOKENS, "question_seconds": QUESTION_SECONDS,
            "skill_limit": SKILL_MAX_TOKENS, "skill_count": SKILL_TOKEN_BASIS,
            "work": self.work, "reflect": self.reflect,
            "train_sha256": digest(self.train), "test_sha256": digest(self.test),
            "rounds": [[q["question_id"] for q in batch] for batch in self.batches()],
            "test": [q["question_id"] for q in self.test],
        }
        self.signature = digest(self.manifest)
        path = self.folder / "manifest.json"
        if path.exists():
            if read(path) != self.manifest:
                raise ValueError("历史批次的题单、提示词或配置不同，请用 --run-id 新建批次")
        elif self.folder.exists() and any(self.folder.iterdir()):
            raise ValueError("已有结果缺少批次清单，请核对目录或使用新的 --run-id")

    def batches(self):
        for i in range(0, len(self.train), BATCH):
            yield self.train[i:i+BATCH]

    def connect(self, roles):
        # 仅两个入口的 --live 分支会读密钥、创建记录并连接真实模型。
        count_skill_tokens("")
        gateway = TrainingGateway([self.models[r] for r in roles], QUESTION_SECONDS, ROOT / ".env")
        save(self.folder / "manifest.json", self.manifest)
        return gateway


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--live", action="store_true", help="正式请求模型并写记录，默认只读预览")
    p.add_argument("--run-id", default="default", help="两阶段使用同一批次名，同名续跑")
    return p


def preview(plan, roles):
    for role in roles:
        model = plan.models[role]
        opts = model["extra_body"]
        effort = opts.get("reasoning_effort") or opts["reasoning"]["effort"]
        print(f"{role}  {model['model']}  {effort}  {model['base_url']}")
    print(f"请求上限 {MAX_TOKENS} token，Skill ≤ {SKILL_MAX_TOKENS} token，"
          f"每题共 {QUESTION_SECONDS} 秒，超时记为未答对并跳过。")
    print(f"记录目录 {plan.folder}")


def call(gateway, model, prompt, payload, remaining):
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    api = gateway.models[model["api_key_env"]]
    return api.chat(SimpleNamespace(client_model=model), messages, MAX_TOKENS, remaining)


def visible(text):
    text = normalize_skill(text)
    text = re.sub(r"(?is)^\s*<think>.*?</think>\s*", "", text)
    if re.match(r"(?i)<think>", text):
        return ""
    match = re.fullmatch(r"\x60{3}[^\n]*\n(.*?)\n?\x60{3}", text, re.S)
    return (match.group(1) if match else text).strip()


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("本题已到时限")
    return seconds


class Judge(SQLiteGrader):
    """作答、预测查询与参考查询共享同一个截止时间。"""

    def __init__(self, deadline):
        super().__init__()
        self.deadline = deadline

    def _execute(self, path, sql):
        self.timeout_seconds = remaining(self.deadline)
        try:
            result = super()._execute(path, sql)
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise TimeoutError("SQL 执行超时") from exc
            raise
        remaining(self.deadline)
        return result

    def compare_results(self, predicted, reference):
        if predicted == reference:
            return GradeResult(True)
        nc, rows = predicted
        rc, target = reference
        n, r = sum(rows.values()), sum(target.values())
        msg = f"结果不符。预测 {n} 行 {nc} 列，参考 {r} 行 {rc} 列。"
        if nc == rc:
            common = sum(min(rows[row], count) for row, count in target.items())
            msg += f"计入重复次数后，多出 {n-common} 行，缺少 {r-common} 行。"
            if rows.keys() == target.keys():
                msg += "行的重复次数不一致。"
            elif n == r:
                msg += "行内容、值的组合或列顺序有差异。"
        return GradeResult(False, msg)


def answer(plan, gateway, role, folder, q, skill):
    """只发送四个作答字段。原始 SQL 先落盘，续跑可只补判分。"""
    path = folder / f"{q['index']:03d}.json"
    model = plan.models[role]
    header = {"question_id": q["question_id"], "index": q["index"], "db_id": q["db_id"],
              "model": model["model"], "skill_sha256": digest(skill),
              "plan_sha256": plan.signature, "role": role}
    row = read(path) if path.exists() else {}
    if row and any(row.get(k) != v for k, v in header.items()):
        raise ValueError(f"断点记录与当前输入不符 {path}")
    if row.get("completed"):
        return row

    start = time.monotonic()
    used = row.get("elapsed_seconds", 0)
    deadline = start + QUESTION_SECONDS - used
    stage = "模型作答"
    if not row:
        row = {**header, "sql": "", "completed": False, "timed_out": False, "is_correct": False}
    try:
        if not row["sql"]:
            payload = {k: q[k] for k in ("question", "evidence", "schema")}
            payload["skill"] = skill
            response = call(gateway, model, plan.work, payload, remaining(deadline))
            row.update(sql=visible(response.content), usage=asdict(response.token_usage))
            remaining(deadline)
            row["elapsed_seconds"] = time.monotonic() - start
            save(path, row)
        if row["sql"]:
            stage = "本地判分"
            result = Judge(deadline).grade(q, row["sql"], DB)
            remaining(deadline)
            error = result.grader_error or ""
            if error.startswith(("参考 SQL", "找不到数据库")) or any(
                    x in error for x in ("disk I/O error", "unable to open database", "malformed database")):
                raise RuntimeError(f"本地判分异常，已保留作答 {path} {error}")
            row.update(is_correct=result.is_correct, execution_error=error,
                       status="correct" if result.is_correct else "incorrect")
        else:
            row.update(status="empty", execution_error="未返回可见 SQL")
    except TimeoutError as exc:
        row.update(status="timeout", timed_out=True, is_correct=False,
                   execution_error=f"{stage}超时（单题上限 {QUESTION_SECONDS} 秒）")
        if hasattr(exc, "token_usage"):
            row["usage"] = asdict(exc.token_usage)
    except ModelError as exc:
        if str(exc) not in ("模型输出被截断", "模型返回空内容"):
            raise RuntimeError(f"模型服务异常，未计错，原命令可续跑 {path} {exc}") from exc
        row.update(status="truncated" if "截断" in str(exc) else "empty",
                   execution_error=str(exc), usage=asdict(exc.token_usage))
    row.update(completed=True, elapsed_seconds=round(used + time.monotonic() - start, 4))
    save(path, row)
    return row
