"""客户端单轮训练与同题复测，共用作答、判分和记录逻辑。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from src.client.assessment.runner import TokenUsage
from src.client.client import Client
from src.common.parameters import ROUND_SIZES, ROUNDS_PER_SEGMENT


ALLOWED_ROUND_SIZES = frozenset(ROUND_SIZES)


@dataclass
class ModelResponse:
    content: str
    token_usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass
class GradeResult:
    is_correct: bool
    grader_error: str = ""


class ModelGateway(Protocol):
    def chat(
        self,
        client: Client,
        messages: list[dict[str, str]],
        max_tokens: int,
    ) -> ModelResponse: ...


class Grader(Protocol):
    def grade(
        self,
        question: dict[str, Any],
        model_answer: str,
        database_root: Path,
    ) -> GradeResult: ...


SkillProvider = Callable[[str, int], tuple[str, int]]


@dataclass
class QuestionTrainingResult:
    question_id: int
    record_path: Path
    is_correct: bool
    error_type: str
    token_usage: TokenUsage
    model_attempts: int
    model_retries: int


@dataclass
class RoundTrainingResult:
    round_id: int
    skill_version: int
    question_ids: list[int]
    correct_count: int
    token_usage: TokenUsage
    questions: list[QuestionTrainingResult]


@dataclass
class TrainingResult:
    client_id: str
    segment_data_size: int
    per_round_size: int
    rounds: list[RoundTrainingResult]
    token_usage: TokenUsage

    @property
    def correct_count(self) -> int:
        return sum(item.correct_count for item in self.rounds)

    @property
    def question_count(self) -> int:
        return sum(len(item.question_ids) for item in self.rounds)


class LocalTrainer:
    def __init__(
        self,
        clients: Mapping[str, Client],
        model_gateway: ModelGateway,
        grader: Grader,
        skill_provider: SkillProvider,
        database_root: Path = Path("dataset/databases"),
        max_tokens: int = 1000,
        max_retries: int = 1,
        simulation: bool = False,
    ):
        if max_retries < 0:
            raise ValueError("max_retries 不能小于 0")
        self.clients = clients
        self.model_gateway = model_gateway
        self.grader = grader
        self.skill_provider = skill_provider
        self.database_root = Path(database_root)
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.simulation = simulation
        self._pools: dict[str, dict[int, dict[str, Any]]] = {}
        self._used: dict[str, set[int]] = {}
        self._paths: dict[str, Path] = {}

    def load_pool(self, client_id: str, data_path: Path | None = None) -> int:
        """每端独立读取训练池，历史复测不消耗新题。"""
        client = self.clients[client_id]
        path = Path(data_path or client.train_data_path)
        if self._paths.get(client_id) != path:
            pool = {}
            for row in self._load_questions(path):
                qid = int(row["question_id"])
                if qid in pool:
                    raise ValueError(f"{client_id} 题号重复 {qid}")
                pool[qid] = row
            self._pools[client_id] = pool
            self._used[client_id] = self._load_used_question_ids(client)
            self._paths[client_id] = path
        return len(self._pools[client_id].keys() - self._used[client_id])

    def train_round(
        self,
        client_id: str,
        round_id: int,
        count: int = 10,
        *,
        data_path: Path | None = None,
    ) -> RoundTrainingResult:
        client = self.clients[client_id]
        if round_id < 1 or count < 1:
            raise ValueError("轮号和题量必须大于 0")
        if self.load_pool(client_id, data_path) < count:
            raise ValueError(f"{client_id} 未使用训练题不足，需要 {count} 道")
        used = self._used[client_id]
        ids = list(islice((q for q in self._pools[client_id] if q not in used), count))
        skill, version = self.skill_provider(client_id, round_id)
        client.round_id = round_id
        client.data_size = count
        client.question_ids = ids.copy()
        result = self._run_questions(client, round_id, ids, skill, version, "train")
        used.update(ids)
        return result

    def retest_round(
        self,
        client_id: str,
        training: RoundTrainingResult,
        skill: str,
        version: int,
    ) -> RoundTrainingResult:
        client = self.clients[client_id]
        if (
            client.round_id != training.round_id
            or client.question_ids != training.question_ids
            or version != training.skill_version + 1
            or version != training.round_id
        ):
            raise ValueError("复测必须使用同轮原题和紧接训练版的新版 Skill")
        return self._run_questions(
            client, training.round_id, training.question_ids, skill, version, "retest"
        )

    def _run_questions(
        self,
        client: Client,
        round_id: int,
        ids: list[int],
        skill: str,
        version: int,
        phase: str,
    ) -> RoundTrainingResult:
        directory = self._record_root(client) / client.client_id / str(round_id) / phase
        if directory.exists() and any(directory.glob("*.json")):
            raise FileExistsError(f"本轮作答记录已存在 {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        usage = TokenUsage()
        results = []
        for qid in ids:
            item = self._train_question(
                client,
                self._pools[client.client_id][qid],
                skill,
                version,
                round_id,
                directory,
                phase,
            )
            results.append(item)
            usage.add(item.token_usage)
        return RoundTrainingResult(
            round_id,
            version,
            ids.copy(),
            sum(q.is_correct for q in results),
            usage,
            results,
        )

    def train(
        self,
        client_id: str,
        segment_data_size: int,
        train_data_path: Path,
    ) -> TrainingResult:
        """兼容旧的整段接口。联邦主循环逐次使用 train_round 和 retest_round。"""
        client = self.clients[client_id]
        size = self._validate_size(segment_data_size)
        result = TrainingResult(client_id, segment_data_size, size, [], TokenUsage())
        client.segment_id = client.segment_id or 1
        for i in range(1, ROUNDS_PER_SEGMENT + 1):
            client.local_round = i
            step = self.train_round(
                client_id, client.round_id + 1, size, data_path=train_data_path
            )
            result.rounds.append(step)
            result.token_usage.add(step.token_usage)
        return result

    def _validate_size(self, segment_data_size: int) -> int:
        if segment_data_size <= 0:
            raise ValueError("segment_data_size 必须大于 0")
        if segment_data_size % ROUNDS_PER_SEGMENT:
            raise ValueError("segment_data_size 必须能被 5 整除")
        per_round_size = segment_data_size // ROUNDS_PER_SEGMENT
        if per_round_size not in ALLOWED_ROUND_SIZES:
            raise ValueError(
                f"每轮题量必须是 {sorted(ALLOWED_ROUND_SIZES)} 之一，"
                f"当前为 {per_round_size}"
            )
        return per_round_size

    def _load_questions(self, path: Path) -> list[dict[str, Any]]:
        rows = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                for name in ("question_id", "db_id", "question", "SQL"):
                    if name not in row:
                        raise ValueError(f"训练题缺少字段 {name}")
                rows.append(row)
        if not rows:
            raise ValueError("训练集为空")
        return rows

    def _load_used_question_ids(self, client: Client) -> set[int]:
        used: set[int] = set()
        client_dir = self._record_root(client) / client.client_id
        if not client_dir.exists():
            return used
        for path in client_dir.glob("*/train/*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            used.add(int(record["question_id"]))
        return used

    def _train_question(
        self,
        client: Client,
        question: dict[str, Any],
        skill_text: str,
        skill_version: int,
        round_id: int,
        round_dir: Path,
        phase: str,
    ) -> QuestionTrainingResult:
        question_id = int(question["question_id"])
        model_answer = ""
        trajectory = ""
        model_error = ""
        grader_error = ""
        error_type = ""
        is_correct = False
        usage = TokenUsage()

        model_attempts = 0
        model_retries = 0
        try:
            messages = self._build_messages(client, question, skill_text)
        except Exception as exc:
            model_error = f"{type(exc).__name__}: {exc}"
            error_type = "input_error"
        else:
            for attempt in range(self.max_retries + 1):
                model_attempts += 1
                try:
                    response = self.model_gateway.chat(
                        client, messages, self.max_tokens
                    )
                except Exception as exc:
                    usage.add(getattr(exc, "token_usage", TokenUsage(call_count=1)))
                    model_error = f"{type(exc).__name__}: {exc}"
                    error_type = "model_error"
                    if attempt < self.max_retries:
                        model_retries += 1
                        continue
                    break

                trajectory = response.content
                usage.add(response.token_usage)
                model_answer = self._extract_sql(response.content)
                if not model_answer:
                    model_error = "模型没有返回 SQL"
                    error_type = "empty_sql"
                break

        if model_answer:
            try:
                grade = self.grader.grade(question, model_answer, self.database_root)
                is_correct = grade.is_correct
                grader_error = grade.grader_error
                if grader_error:
                    error_type = "grader_error"
            except Exception as exc:
                grader_error = f"{type(exc).__name__}: {exc}"
                error_type = "grader_error"

        record = {
            "client_id": client.client_id,
            "segment_id": client.segment_id,
            "local_round": client.local_round,
            "round_id": round_id,
            "question_id": question_id,
            "phase": phase,
            "simulation": self.simulation,
            "db_id": question["db_id"],
            "skill_version": skill_version,
            "question": question["question"],
            "evidence": question.get("evidence", ""),
            "trajectory": trajectory,
            "model_answer": model_answer,
            "reference_answer": question["SQL"],
            "grading_reference": getattr(
                self.grader, "simulated_reference", question["SQL"]
            ),
            "is_correct": is_correct,
            "grader_error": grader_error,
            "model_error": model_error,
            "error_type": error_type,
            "model_attempts": model_attempts,
            "model_retries": model_retries,
            "token_usage": usage.to_dict(
                client.client_id,
                client.client_model.get("model"),
                is_example=self.simulation,
                status="simulated" if self.simulation else "completed",
            ),
        }
        record_path = round_dir / f"{question_id}.json"
        record_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return QuestionTrainingResult(
            question_id=question_id,
            record_path=record_path,
            is_correct=is_correct,
            error_type=error_type,
            token_usage=usage,
            model_attempts=model_attempts,
            model_retries=model_retries,
        )

    def _build_messages(
        self,
        client: Client,
        question: dict[str, Any],
        skill_text: str,
    ) -> list[dict[str, str]]:
        schema_path = self.database_root / question["db_id"] / "schema.sql"
        if not schema_path.is_file():
            raise FileNotFoundError(f"缺少数据库结构 {schema_path}")
        schema = schema_path.read_text(encoding="utf-8")
        work_prompt = self._read_prompt(
            client.work_prompt,
            "请根据题目和数据库结构生成只读 SQL，只返回 SQL。",
        )
        user_prompt = (
            f"{work_prompt}\n\n"
            f"当前 Skill\n{skill_text}\n\n"
            f"题目\n{question['question']}\n\n"
            f"补充说明\n{question.get('evidence', '')}\n\n"
            f"数据库结构\n{schema}"
        )
        return [{"role": "user", "content": user_prompt}]

    def _read_prompt(self, path: Path, default: str) -> str:
        path = Path(path)
        if path.is_file():
            return path.read_text(encoding="utf-8")
        return default

    def _extract_sql(self, content: str) -> str:
        text = content.strip()
        if text.startswith("```") and text.endswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3:
                text = "\n".join(lines[1:-1]).strip()
        return text

    def _record_root(self, client: Client) -> Path:
        if client.question_record is None:
            return Path("records/question_record")
        return Path(client.question_record)
