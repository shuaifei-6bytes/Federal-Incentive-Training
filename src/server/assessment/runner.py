"""服务器在同一批验证题上分别测试空白基准和定稿 Skill，不进行反思。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from src.client.assessment.grader import SpreadsheetGrader, excel_path
from src.client.assessment.model import ChatModel, OfflineModel
from src.client.assessment.runner import QuestionResult, TokenUsage, load_questions
from src.common.skill_tokens import skill_token_record
from src.client.assessment.solver import SpreadsheetSolver
from src.server.server import Server

from .scorer import calculate_reflect_scores

ROOT = Path(__file__).resolve().parents[3]
VALIDATION_SIZE = 100


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data):
    # 断电或中断不能留下半份可被复用的 JSON。
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_exec_score(cid, score):
    if score is not None and (type(score) not in (int, float) or not 0 <= score <= 1):
        raise ValueError(f"{cid} 的 exec_score 需为 0 到 1 之间的正确率")


def _load_skills(folder, specs, live):
    if not specs or {p.name for p in folder.iterdir() if p.is_dir()} != set(specs):
        raise ValueError("Skill 目录必须与配置中的客户端名单完全一致")
    skills = {}
    for cid, spec in specs.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", cid) or cid.casefold() == "baseline":
            raise ValueError("非法客户端标识")
        path = folder / cid / "skill.md"
        info = _read(path.with_name("token_usage.json"))
        if info["client_id"] != cid or info["model"] != spec["model"]:
            raise ValueError(f"{cid} 的身份或模型与配置不符")
        completed = info["status"] == "completed" and info["is_example"] is False
        example = (
            info["status"] in ("simulated", "example_no_model_calls")
            and info["is_example"] is True
        )
        if not completed and (live or not example):
            raise ValueError(f"{cid} 未完成真实评估或提交了示例 Skill")
        if not path.read_text(encoding="utf-8-sig").strip():
            raise ValueError(f"{cid} 的 Skill 为空")
        _check_exec_score(cid, spec.get("exec_score"))
        skills[cid] = path
    return skills


def _model(spec, timeout, live):
    if not live:
        return OfflineModel()
    from dotenv import dotenv_values

    name = spec["api_key_env"]
    key = os.environ.get(name) or dotenv_values(ROOT / ".env", interpolate=False).get(
        name
    )
    if not key:
        raise ValueError(f"未配置服务器模型的环境变量 {name}")
    return ChatModel(key, timeout)


@dataclass(frozen=True)
class _Session:
    """满足 Excel 作答器的接口。所有组只使用服务器配置。"""

    client_model: dict
    work_prompt: Path
    client_skill: Path
    question_record: Path


def _evaluate_one(solver, session, question, root, retries, simulation):
    qid = question["question_id"]
    path = session.question_record / f"{qid}.json"
    previous = _read(path) if path.is_file() else None
    usage = TokenUsage()
    attempts = 0
    if previous is not None:
        if (
            previous["question_id"] != qid
            or previous["group"] != session.question_record.name
            or previous["simulation"] != simulation
        ):
            raise ValueError(f"{path} 的评估记录不匹配")
        if previous["status"] == "completed" and type(previous["is_correct"]) is bool:
            return previous
        usage = TokenUsage(**previous["token_usage"])
        attempts = previous["attempts"]

    for _ in range(retries + 1):
        attempts += 1
        try:
            result = solver(session, question, root, math.inf)
            if result.question_id != qid:
                raise ValueError("作答题号不匹配")
        except Exception as exc:
            result = QuestionResult(
                qid,
                error=str(exc) or type(exc).__name__,
                token_usage=getattr(exc, "token_usage", TokenUsage()),
            )
        usage.add(result.token_usage)
        # 模型给出的非法操作属于答错。接口、重算、判分故障保留为缺失。
        failed = bool(result.error or result.grader_error)
        record = {
            "question_id": qid,
            "group": session.question_record.name,
            "simulation": simulation,
            "status": "failed" if failed else "completed",
            "attempts": attempts,
            "is_correct": None if failed else result.is_correct,
            "trajectory": result.trajectory,
            "feedback": result.feedback,
            "execution_error": result.execution_error,
            "error": result.error or result.grader_error,
            "token_usage": asdict(usage),
        }
        _write(path, record)
        if not failed:
            break
    return record


def _evaluate_groups(
    solver, model_spec, prompt, skills, questions, root, output, options, simulation
):
    matrix = {}
    usage = TokenUsage()
    groups = {}
    with ThreadPoolExecutor(max_workers=options["max_workers"]) as pool:
        for group, skill in skills.items():
            folder = output / group
            folder.mkdir(exist_ok=True)
            session = _Session(model_spec, prompt, skill, folder)

            def evaluate(question):
                return _evaluate_one(
                    solver, session, question, root, options["max_retries"], simulation
                )

            rows = list(pool.map(evaluate, questions))
            group_usage = TokenUsage()
            for row in rows:
                group_usage.add(TokenUsage(**row["token_usage"]))
            usage.add(group_usage)
            groups[group] = asdict(group_usage)
            _write(
                output / "token_usage.json",
                {
                    "simulation": simulation,
                    "model": model_spec["model"],
                    "groups": groups,
                    "total": asdict(usage),
                },
            )
            failed = [r["question_id"] for r in rows if r["status"] != "completed"]
            if failed:
                raise RuntimeError(
                    f"{group} 仍有 {len(failed)} 题未完成，首题 {failed[0]}。检查记录后重跑可续评"
                )
            matrix[group] = {row["question_id"]: row["is_correct"] for row in rows}
            print(
                f"{group} 已完成 {len(rows)} 题，答对 {sum(matrix[group].values())} 题",
                flush=True,
            )
    return matrix


def _prepare_run(output, manifest):
    path = output / "run.json"
    if path.is_file():
        if _read(path) != manifest:
            raise ValueError(
                "题库、Skill 或评测设置与已有记录不一致，请指定新的输出根目录"
            )
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("评估目录已有记录但缺少 run.json，无法续评")
        output.mkdir(parents=True, exist_ok=True)
        _write(path, manifest)
    blank = output / "baseline.md"
    if not blank.exists():
        blank.touch()
    elif blank.read_bytes():
        raise ValueError("基准 Skill 必须为空")
    return blank


def run_assessment(
    config: dict, skills_dir: Path, output_root: Path = ROOT, *, live=False
) -> Path:
    """单次实验只比较同一批上传。输入一致时按题续跑，返回结果目录。"""
    options = config["server_assessment"]
    specs = yaml.safe_load((ROOT / config["clients"]).read_text(encoding="utf-8"))[
        "clients"
    ]
    model_spec = yaml.safe_load((ROOT / options["server"]).read_text(encoding="utf-8"))[
        "server"
    ]
    skills_dir = skills_dir.resolve()
    skills = _load_skills(skills_dir, specs, live)
    lengths = {
        cid: skill_token_record(path.read_text(encoding="utf-8"))
        for cid, path in skills.items()
    }
    settings = {
        key: config[key]
        for key in (
            "work_max_tokens",
            "preview_chars",
            "calc_timeout",
            "request_timeout",
        )
    }
    for name, value in {
        **settings,
        "max_workers": options["max_workers"],
        "max_retries": options["max_retries"],
    }.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"评估参数 {name} 无效")
        if value < 0 or (value == 0 and name != "max_retries"):
            raise ValueError(f"评估参数 {name} 无效")
        if not name.endswith("timeout") and type(value) is not int:
            raise ValueError(f"评估参数 {name} 必须为整数")

    inputs, answers = excel_path(ROOT / options["inputs"]), excel_path(ROOT / options["answers"])
    prompt = ROOT / options["work_prompt"]
    questions = load_questions(inputs, expected=VALIDATION_SIZE)
    grader = SpreadsheetGrader(answers)
    if {q["question_id"] for q in questions} != grader.answers.keys() or len(
        {q["id"] for q in questions}
    ) != len(questions):
        raise ValueError("验证题与判分题必须一一对应且来源题号唯一")
    workbooks = {}
    for q in questions:
        grader.check_question(q)
        path = (inputs.parent / q["init_xlsx"]).resolve()
        if path.name != "init.xlsx" or not path.is_relative_to(inputs.parent.resolve()):
            raise ValueError("初始工作簿路径错误")
        qid = q["question_id"]
        workbooks[qid] = [_digest(path), _digest(grader.answers[qid][1])]

    base = output_root / (
        "records/assessment" if live else "records/simulations/assessment"
    )
    output = base / "scores" / skills_dir.name
    manifest = {
        "version": 1,
        "simulation": not live,
        "model": model_spec["model"],
        "model_sha256": hashlib.sha256(
            json.dumps(model_spec, sort_keys=True).encode()
        ).hexdigest(),
        "settings": settings,
        "prompt": _digest(prompt),
        "inputs": _digest(inputs),
        "answers": _digest(answers),
        "workbooks": workbooks,
        "skills": {cid: _digest(path) for cid, path in skills.items()},
    }
    blank = _prepare_run(output, manifest)
    solver = SpreadsheetSolver(
        _model(model_spec, settings["request_timeout"], live),
        grader,
        settings["work_max_tokens"],
        settings["preview_chars"],
        settings["calc_timeout"],
    )
    matrix = _evaluate_groups(
        solver,
        model_spec,
        prompt,
        {"baseline": blank, **skills},
        questions,
        inputs.parent,
        output,
        options,
        not live,
    )
    baseline = matrix.pop("baseline")
    report = calculate_reflect_scores(baseline, matrix)
    for cid, client in report.clients.items():
        client.update(lengths[cid])
        client["model"] = specs[cid]["model"]
        client["exec_score"] = specs[cid].get("exec_score")
    _write(output / "question_weights.json", report.questions)
    _write(
        output / "scores.json",
        {
            "simulation": not live,
            "status": "simulated" if not live else "completed",
            "model": model_spec["model"],
            "baseline_accuracy": sum(baseline.values()) / len(baseline),
            "discriminative": report.discriminative,
            "weight_sum": report.weight_sum,
            "clients": report.clients,
        },
    )
    return output


def load_scores(server: Server, scores_path: Path, *, simulation: bool = False) -> None:
    """按运行模式隔离正式和模拟评估。未配置 E 时保留已登记的值。"""
    report = _read(scores_path)
    if simulation:
        if report["simulation"] is not True or report["status"] != "simulated":
            raise ValueError("离线模拟只允许导入模拟评估")
    elif report["simulation"] is not False or report["status"] != "completed":
        raise ValueError("只允许导入已完成的真实评估")
    if (
        server.server_model.get("model")
        and report.get("model")
        and (server.server_model["model"] != report["model"])
    ):
        raise ValueError("评估使用的服务器模型与当前配置不匹配")
    clients = report["clients"]
    if not clients or clients.keys() != server.clients.keys():
        raise ValueError("评估客户端与服务器登记名单不一致")
    for cid, row in clients.items():
        if server.clients[cid].client_model["model"] != row["model"]:
            raise ValueError(f"{cid} 的客户端模型不匹配")
        _check_exec_score(cid, row["exec_score"])
        score = row["reflect_score"]
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("反思分数超出范围")
    for cid, row in clients.items():
        server.clients[cid].reflect_score = row["reflect_score"]
        if row["exec_score"] is not None:
            server.clients[cid].exec_score = row["exec_score"]
