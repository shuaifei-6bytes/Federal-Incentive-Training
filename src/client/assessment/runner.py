"""客户端初始化 Skill 评估。"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from src.client.client import Client
from src.common.skill_tokens import normalize_skill, skill_token_record


@dataclass
class TokenUsage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    call_count: int = 0

    def add(self, other: "TokenUsage") -> None:
        self.input_tokens += other.input_tokens
        self.cached_input_tokens += other.cached_input_tokens
        self.output_tokens += other.output_tokens
        self.call_count += other.call_count

    @property
    def billable_input_tokens(self) -> int:
        return max(self.input_tokens - self.cached_input_tokens, 0)

    @property
    def raw_total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def effective_total_tokens(self) -> int:
        return self.billable_input_tokens + self.output_tokens

    def to_dict(
        self,
        client_id: str,
        model: str | None,
        is_example: bool = False,
        status: str = "completed",
    ) -> dict[str, Any]:
        return {
            "client_id": client_id,
            "model": model,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "billable_input_tokens": self.billable_input_tokens,
            "output_tokens": self.output_tokens,
            "raw_total_tokens": self.raw_total_tokens,
            "effective_total_tokens": self.effective_total_tokens,
            "call_count": self.call_count,
            "is_example": is_example,
            "status": status,
        }


@dataclass
class QuestionResult:
    question_id: str
    trajectory: str = ""
    is_correct: bool = False
    grader_error: str = ""
    error: str = ""
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    instruction: str = ""
    skill_version: int = 0
    answer_position: str = ""
    execution_error: str = ""
    feedback: str = ""
    attempts: list[dict] = field(default_factory=list)


@dataclass
class ReflectionResult:
    skill_text: str
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    edits: list[dict] | None = None


@dataclass
class AssessmentResult:
    client_id: str
    skill_text: str
    token_usage: TokenUsage
    skill_path: Path
    token_path: Path
    elapsed_seconds: float
    completed_questions: int
    total_questions: int
    completed: bool
    error: str = ""
    successful_reflections: int = 0
    reflection_calls: int = 0


SolveQuestion = Callable[[Client, dict[str, Any], Path, float], QuestionResult]
Reflect = Callable[[Client, list[QuestionResult], str, float], ReflectionResult]


BATCH_SIZE = 5
BATCHES = 4
MAX_REFLECT_CALLS = 6


def _save(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


class AssessmentRunner:
    """每个客户端独立处理四批题。重试只能重放当前批的反思。"""

    def __init__(
        self,
        solve_question: SolveQuestion,
        reflect: Reflect,
        *,
        simulation=False,
        question_time_limit: float | None = None,
    ):
        self.solve_question = solve_question
        self.reflect = reflect
        self.simulation = simulation
        self.question_time_limit = question_time_limit

    def _answer(self, client, q, root, seconds, version):
        try:
            item = self.solve_question(client, q, root, seconds)
            if item.question_id != q["question_id"]:
                raise ValueError("作答题号不匹配")
        except Exception as exc:
            if isinstance(exc, TimeoutError):
                message = "规定时间内未完成"
            else:
                message = str(exc) or type(exc).__name__
            item = QuestionResult(
                q["question_id"],
                trajectory=getattr(exc, "partial_content", "") or "",
                error=message,
                token_usage=getattr(exc, "token_usage", TokenUsage()),
            )
        item.instruction = q.get("instruction", "")
        item.skill_version = version
        item.answer_position = q.get("answer_position", "")
        _save(
            client.question_record / f"{item.question_id}.json",
            {
                "client_id": client.client_id,
                "batch": version + 1,
                "simulation": self.simulation,
                **asdict(item),
            },
        )
        return item

    def _reflect_once(self, client, results, skill, seconds, attempt, deadline):
        version = results[0].skill_version
        failure = ""
        timed_out = False
        try:
            reply = self.reflect(client, results, skill, seconds)
        except TimeoutError as exc:
            timed_out = True
            failure = "反思请求超时"
            reply = ReflectionResult(
                "", getattr(exc, "token_usage", TokenUsage(call_count=1))
            )
        except Exception as exc:
            failure = str(exc) or type(exc).__name__
            reply = ReflectionResult("", getattr(exc, "token_usage", TokenUsage()))
        if time.monotonic() >= deadline:
            failure = "客户端评估总时限已到"
            timed_out = False
        _save(
            client.question_record / f"reflection_{attempt}.json",
            {
                "client_id": client.client_id,
                "simulation": self.simulation,
                "batch": version + 1,
                "attempt": attempt,
                "input_version": version,
                "question_ids": [item.question_id for item in results],
                "skill_text": reply.skill_text,
                **(skill_token_record(reply.skill_text) if not failure else {}),
                "output_version": None if failure else version + 1,
                "timeout": timed_out,
                "error": failure,
                "token_usage": asdict(reply.token_usage),
            },
        )
        return reply, failure, timed_out

    def run(
        self,
        question_path: Path,
        client: Client,
        time_limit: float | None,
        reflect_times: int,
        output_dir: Path,
        *,
        record_dir: Path | None = None,
    ) -> AssessmentResult:
        if time_limit is not None and (
            not math.isfinite(time_limit) or time_limit <= 0
        ):
            raise ValueError("time_limit 必须是正数或 None")
        if reflect_times != BATCHES:
            raise ValueError("20 道题每 5 题反思一次，需完成 4 次反思")
        if self.question_time_limit is not None and (
            not math.isfinite(self.question_time_limit) or self.question_time_limit <= 0
        ):
            raise ValueError("question_time_limit 必须为正数或 None")

        started = time.monotonic()
        deadline = started + time_limit if time_limit is not None else math.inf
        questions = load_questions(question_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        if any(output_dir.iterdir()):
            raise FileExistsError(f"评估产物已存在 {output_dir}")
        record_dir = record_dir or output_dir / "records"
        record_dir.mkdir(parents=True, exist_ok=False)
        # 只改本次评估的副本，避免覆盖正式联邦训练的 Skill 版本与记录路径。
        client = replace(
            client, question_record=record_dir, client_skill=output_dir / "v0.md"
        )
        client.client_skill.write_text("", encoding="utf-8")
        skill_path = output_dir / "skill.md"
        token_path = output_dir / "token_usage.json"
        usage = TokenUsage()
        answered = correct = version = attempts = 0
        work_calls = retries = unreported = 0
        failed_questions = []
        skill = error = ""

        def remaining():
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError("客户端评估总时限已到")
            return seconds

        try:
            for batch in range(1, BATCHES + 1):
                first = (batch - 1) * BATCH_SIZE
                results = []
                for q in questions[first : first + BATCH_SIZE]:
                    seconds = remaining()
                    if self.question_time_limit is not None:
                        seconds = min(seconds, self.question_time_limit)
                    item = self._answer(
                        client, q, question_path.parent, seconds, version
                    )
                    usage.add(item.token_usage)
                    work_calls += item.token_usage.call_count
                    retries += max(0, len(item.attempts) - 1)
                    unreported += sum(
                        a["token_usage"]["call_count"]
                        for a in item.attempts
                        if not a["usage_reported"]
                    )
                    results.append(item)
                    if item.error or item.grader_error:
                        failed_questions.append(q["question_id"])
                        print(
                            f"{client.client_id} {q['question_id']} 失败："
                            f"{item.error or item.grader_error}",
                            flush=True,
                        )
                        continue
                    answered += 1
                    correct += int(item.is_correct)

                while True:
                    seconds = remaining()
                    attempts += 1
                    reply, failure, timed_out = self._reflect_once(
                        client, results, skill, seconds, attempts, deadline
                    )
                    usage.add(reply.token_usage)
                    if timed_out:
                        # 剩余调用必须够完成所有未成功的批次（含本批）。
                        if MAX_REFLECT_CALLS - attempts < BATCHES - version:
                            raise RuntimeError("反思超时，已耗尽两次共享重试机会")
                        continue
                    if failure:
                        raise RuntimeError(failure)
                    skill = normalize_skill(reply.skill_text)
                    version = batch
                    if batch < BATCHES:
                        client.client_skill = output_dir / f"v{version}.md"
                        client.client_skill.write_text(skill, encoding="utf-8")
                    break
            remaining()
        except (RuntimeError, TimeoutError) as exc:
            error = str(exc)

        completed = version == BATCHES and not error
        status = (
            "incomplete"
            if not completed
            else ("simulated" if self.simulation else "completed")
        )
        totals = usage.to_dict(
            client.client_id,
            client.client_model.get("model"),
            is_example=self.simulation,
            status=status,
        )
        totals["work_calls_without_full_usage"] = unreported
        _save(token_path, totals)
        elapsed = time.monotonic() - started
        _save(
            record_dir / "summary.json",
            {
                "client_id": client.client_id,
                "status": status,
                "simulation": self.simulation,
                "completed": completed,
                "completed_questions": answered,
                "attempted_questions": answered + len(failed_questions),
                "failed_questions": failed_questions,
                "correct_questions": correct,
                "total_questions": len(questions),
                "successful_reflections": version,
                **skill_token_record(skill),
                "reflection_calls": attempts,
                "time_limit": time_limit,
                "question_time_limit": self.question_time_limit,
                "work_policy": getattr(self.solve_question, "policy", None),
                "work_calls": work_calls,
                "work_retries": retries,
                "work_calls_without_full_usage": unreported,
                "elapsed_seconds": elapsed,
                "error": error,
            },
        )
        if completed:
            skill_path.write_text(skill, encoding="utf-8")
        return AssessmentResult(
            client.client_id,
            skill if completed else "",
            usage,
            skill_path,
            token_path,
            elapsed,
            answered,
            len(questions),
            completed,
            error,
            version,
            attempts,
        )


def load_questions(
    question_path: Path, *, expected: int = BATCH_SIZE * BATCHES
) -> list[dict[str, Any]]:
    rows = []
    with question_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if len(rows) != expected:
        raise ValueError(f"买方题目必须为 {expected} 道，当前为 {len(rows)} 道")
    ids = [row.get("question_id") for row in rows]
    if not all(
        isinstance(qid, str) and re.fullmatch(r"[A-Za-z0-9_-]+", qid) for qid in ids
    ):
        raise ValueError("题号缺失或非法")
    if len(set(ids)) != len(ids):
        raise ValueError("买方题号重复")
    if any("golden_xlsx" in row for row in rows):
        raise ValueError("作答端数据不能包含 golden_xlsx")
    return rows


def create_experiment_dir(
    output_root: Path,
    client_ids: list[str],
    experiment_time: datetime | str | None = None,
) -> Path:
    if experiment_time is None:
        experiment_time = datetime.now()
    if isinstance(experiment_time, str):
        name = experiment_time
    else:
        name = experiment_time.strftime("%Y%m%d_%H%M%S")
    if not name or name == ".." or Path(name).name != name:
        raise ValueError("实验目录名不合法")

    if not client_ids or len(set(client_ids)) != len(client_ids):
        raise ValueError("客户端列表为空或存在重复客户端")
    for client_id in client_ids:
        if not client_id or client_id == ".." or Path(client_id).name != client_id:
            raise ValueError(f"客户端目录名不合法 {client_id}")
    experiment_dir = output_root / name
    experiment_dir.mkdir(parents=True, exist_ok=False)
    for client_id in client_ids:
        (experiment_dir / client_id).mkdir()
    return experiment_dir


def run_assessments(
    question_path: Path,
    clients: list[Client],
    time_limit: float | None,
    reflect_times: int,
    output_root: Path,
    runner_factory: Callable[[Client], AssessmentRunner],
    experiment_time: datetime | str | None = None,
    max_workers: int | None = None,
    records_root: Path | None = None,
) -> list[AssessmentResult]:
    experiment_dir = create_experiment_dir(
        output_root, [client.client_id for client in clients], experiment_time
    )

    records = records_root / experiment_dir.name if records_root else None
    if records:
        records.mkdir(parents=True, exist_ok=False)

    def work(client: Client) -> AssessmentResult:
        runner = runner_factory(client)
        return runner.run(
            question_path,
            client,
            time_limit,
            reflect_times,
            experiment_dir / client.client_id,
            record_dir=records / client.client_id if records else None,
        )

    if max_workers is None:
        max_workers = len(clients)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(work, clients))


def create_example(
    output_root: Path,
    client_models: Mapping[str, str],
    experiment_time: datetime | str | None = None,
) -> Path:
    experiment_dir = create_experiment_dir(
        output_root, list(client_models), experiment_time
    )
    for client_id, model in client_models.items():
        client_dir = experiment_dir / client_id
        (client_dir / "skill.md").write_text(
            f"# {client_id} 示例 Skill\n\n这是目录结构示例，不是真实模型训练结果。\n",
            encoding="utf-8",
        )
        record = TokenUsage().to_dict(
            client_id,
            model,
            is_example=True,
            status="example_no_model_calls",
        )
        (client_dir / "token_usage.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    (experiment_dir / "实验说明.md").write_text(
        "# 目录结构示例\n\n"
        "本目录仅用于展示评估产物结构，没有调用模型。\n"
        "每个客户端目录包含 skill.md 和 token_usage.json。\n"
        "token_usage.json 只记录 token，不记录金额。\n",
        encoding="utf-8",
    )
    return experiment_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="创建评估 Skill 目录示例")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("skills/assessment_skills"),
    )
    parser.add_argument(
        "--client-config",
        type=Path,
        default=Path("configs/clients/client_config.yaml"),
    )
    parser.add_argument("--experiment-time", default=None)
    args = parser.parse_args()

    config = yaml.safe_load(args.client_config.read_text(encoding="utf-8"))
    client_models = {
        client_id: values["model"] for client_id, values in config["clients"].items()
    }
    experiment_dir = create_example(
        args.output_root, client_models, args.experiment_time
    )
    print(experiment_dir)


if __name__ == "__main__":
    main()
