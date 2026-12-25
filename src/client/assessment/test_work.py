"""单题预算与纠错的离线单元测试。只用合成工作簿及内存 HTTP 响应。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openpyxl import Workbook, load_workbook

from . import __main__ as entry
from . import work
from .generation import GenerationStopped, WorkStream
from .model import ChatModel
from .reflector import _question
from .runner import AssessmentRunner, TokenUsage
from .solver import SpreadsheetSolver
from .work import ClientWorkSolver


ANSWER = '{"edits":[{"sheet":"Sheet","range":"B1","value":7}]}'
START = '{"edits":[{"sheet":"Sheet","range":"B1","formula":"='
USAGE = {
    "prompt_tokens": 30,
    "completion_tokens": 20,
    "prompt_tokens_details": {"cached_tokens": 5},
}


def delta(text):
    return {"choices": [{"delta": {"content": text}}]}


class Events(httpx.AsyncByteStream):
    def __init__(self, *events):
        self.events = events
        self.closed = False
        self.read_count = 0

    async def __aiter__(self):
        for event in self.events:
            self.read_count += 1
            data = event if isinstance(event, str) else json.dumps(event)
            yield f"data: {data}\n\n".encode()

    async def aclose(self):
        self.closed = True


def stream(events):
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=events
    )


def complete(text=ANSWER, reason="stop"):
    return stream(
        Events(
            delta(text),
            {"choices": [{"delta": {}, "finish_reason": reason}]},
            {"choices": [], "usage": USAGE},
            "[DONE]",
        )
    )


@pytest.fixture
def case():
    with TemporaryDirectory(dir=Path(__file__).parent) as temp:
        root = Path(temp)
        book = Workbook()
        book.active["A1"] = 11
        book.save(root / "init.xlsx")
        book.close()
        (root / "skill.md").write_text("", encoding="utf-8")
        (root / "prompt.md").write_text("作答", encoding="utf-8")
        client = SimpleNamespace(
            client_id="c",
            client_skill=root / "skill.md",
            work_prompt=root / "prompt.md",
            question_record=root,
            client_model={
                "base_url": "https://example.invalid",
                "model": "fake",
                "extra_body": {"enable_thinking": False},
            },
        )
        q = {
            "question_id": "q",
            "answer_sheet": "Sheet",
            "answer_position": "B1:C1",
            "instruction": "合成题",
            "init_xlsx": "init.xlsx",
        }
        responses = []
        requests = []

        def provider(request):
            requests.append(json.loads(request.content))
            return responses.pop(0)

        model = ChatModel("test", 120, transport=httpx.MockTransport(provider))
        # 与运行脚本的退避封装相同，若调用外层 chat 就会多用一次重试。
        outer = SimpleNamespace(inner=model, chat=Mock(side_effect=AssertionError()))
        grader = Mock()
        grader.grade.return_value = (True, "目标区域共 2 格，0 格不符")
        solver = ClientWorkSolver(outer, grader, 16384, 1000, 60)
        yield SimpleNamespace(
            root=root,
            client=client,
            question=q,
            requests=requests,
            responses=responses,
            solver=solver,
            grader=grader,
            outer=outer,
            answer=lambda: AssessmentRunner(solver, Mock())._answer(
                client, q, root, 180, 0
            ),
        )


def test_interrupt_across_chunks_retry_and_reflect(case):
    events = Events(
        delta(START + "SUBSTITUTE(" * 16 + "sub"),
        {**delta("stitute("), "usage": USAGE},
        delta("不应继续接收"),
    )
    case.responses.extend([stream(events), complete()])
    item = case.answer()
    assert events.closed and events.read_count == 2
    assert item.is_correct and item.token_usage == TokenUsage(60, 10, 40, 2)
    assert len(case.requests) == 2
    case.outer.chat.assert_not_called()
    for body in case.requests:
        assert body["max_tokens"] == 1536 and body["stream"]
        assert body["stream_options"]["include_usage"] and not body["enable_thinking"]
    assert "换一种解法" in case.requests[1]["messages"][0]["content"]
    assert case.requests[0]["messages"][1] == case.requests[1]["messages"][1]
    record = json.loads((case.root / "q.json").read_text(encoding="utf-8"))
    assert [a["status"] for a in record["attempts"]] == ["repetition", "correct"]
    assert record["attempts"][0]["trajectory"].endswith("substitute(")
    evidence = _question(1, item)
    assert evidence["is_correct"] and evidence["can_revise"]
    assert "SUBSTITUTE" in evidence["prior_attempts"][0]["error"]


def test_nested_boundary_and_repeated_formulas_only():
    guard = WorkStream(1536)
    guard.feed(delta(START + "IF(" * 16))
    with pytest.raises(GenerationStopped, match="16 层"):
        guard.feed(delta("if ("))
    guard = WorkStream(1536)
    guard.feed(delta(json.dumps({"edits": [{"values": [["IF(" * 40]]}]})))
    guard = WorkStream(1536)
    with pytest.raises(GenerationStopped, match="长公式"):
        guard.feed(delta(START + "IFERROR(VLOOKUP(A1,B1:C8,2,0),0)+" * 4))


@pytest.mark.parametrize("text", ["We need to answer", "{}", ANSWER + "extra"])
def test_two_bad_attempts_stop(case, text):
    case.responses.extend([complete(text), complete(text)])
    result = case.answer()
    assert result.error and not result.is_correct and len(case.requests) == 2
    assert result.token_usage.call_count == 2
    assert result.attempts[1]["correction"]
    assert _question(1, result)["can_revise"]
    case.grader.grade.assert_not_called()


def test_truncation_usage_and_missing_usage_on_cutoff(case):
    case.responses.extend([complete(START, "length"), complete("We need")])
    item = case.answer()
    assert "简化公式" in case.requests[1]["messages"][0]["content"]
    assert [a["status"] for a in item.attempts] == ["truncated", "invalid_json"]
    assert [a["usage_reported"] for a in item.attempts] == [True, False]
    assert item.token_usage == TokenUsage(30, 5, 20, 2)


def test_service_retry_cannot_multiply_content_retry(case, monkeypatch):
    waits = []
    monkeypatch.setattr(
        work, "time", SimpleNamespace(monotonic=lambda: 0, sleep=waits.append)
    )
    case.responses.extend([httpx.Response(429), complete("分析"), complete()])
    item = case.answer()
    assert waits == [5] and len(case.requests) == 2
    assert [a["status"] for a in item.attempts] == ["transport", "invalid_json"]
    assert item.token_usage.call_count == 2
    assert item.error and not item.is_correct


def test_length_and_partial_usage_on_incomplete_stream(case):
    events = Events(
        {"choices": [{"delta": {"reasoning_content": "不应写入正文"}}]},
        {**delta(START), "usage": {**USAGE, "completion_tokens": 1536}},
        delta("不应继续接收"),
    )
    case.responses.extend([stream(events), complete()])
    item = case.answer()
    assert events.closed and events.read_count == 2
    assert item.attempts[0]["trajectory"] == START
    assert item.attempts[0]["status"] == "truncated"
    assert item.token_usage.output_tokens == 1556


def test_grader_exception_does_not_send_reference_data(case):
    case.grader.grade.side_effect = ValueError("golden.xlsx PRIVATE_REFERENCE")
    case.responses.append(complete())
    evidence = _question(1, case.answer())
    assert evidence["grader_error"] == "判分失败：ValueError"
    assert not evidence["can_revise"]
    assert "PRIVATE_REFERENCE" not in json.dumps(evidence)


def test_completed_after_deadline_does_not_score(case, monkeypatch):
    clock = [0]
    monkeypatch.setattr(work, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def slow_grade(*args):
        clock[0] += 121
        return True, "目标区域共 2 格，0 格不符"

    case.grader.grade.side_effect = slow_grade
    case.responses.append(complete())
    item = case.answer()
    assert not item.is_correct and item.attempts[0]["status"] == "timeout"
    assert len(case.requests) == 1


def test_retry_reopens_clean_workbook(case):
    bad = '{"edits":[{"sheet":"Sheet","range":"C1","value":99},{"sheet":"Sheet","range":"X9","value":1}]}'
    case.responses.extend([complete(bad), complete()])
    assert case.answer().is_correct
    book = load_workbook(case.root / "q/output.xlsx")
    try:
        assert book.active["B1"].value == 7
        assert book.active["C1"].value is None
    finally:
        book.close()
    assert "超出" in case.requests[1]["messages"][0]["content"]


def test_wrong_answer_is_not_retried_and_buffered_json_is_accepted(case):
    case.responses.append(
        httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": ANSWER}, "finish_reason": "stop"}],
                "usage": USAGE,
            },
        )
    )
    case.grader.grade.return_value = (False, "目标区域共 2 格，1 格不符")
    item = case.answer()
    assert not item.is_correct and not item.error and len(case.requests) == 1
    assert not item.attempts[0]["streamed"]
    assert item.attempts[0]["status"] == "incorrect"


def test_timeout_shares_budget_and_is_not_formula_evidence(case, monkeypatch):
    clock = [0]
    waits = []
    monkeypatch.setattr(work, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def timeout(client, messages, limit, remaining, **kwargs):
        waits.append(remaining)
        clock[0] += 60
        raise TimeoutError("模型请求超时")

    monkeypatch.setattr(case.solver.model, "chat", timeout)
    item = case.answer()
    assert len(waits) == 2 and all(0 < t <= 60 for t in waits)
    assert not _question(1, item)["can_revise"]
    assert item.token_usage.call_count == 2
    clock[0] = 0
    item = case.solver(case.client, case.question, case.root, 10)
    assert len(item.attempts) == 1 and waits[-1] <= 10


def test_client_entry_enforces_limits_without_changing_other_requests(
    case, monkeypatch
):
    config = entry._read(entry.ROOT / "configs/assessment.yaml")
    config["work_max_tokens"] = 16384
    dispatch = Mock()
    monkeypatch.setattr(entry, "run_assessments", dispatch)
    monkeypatch.setattr(entry, "ChatModel", lambda *args: case.outer)
    monkeypatch.setattr("dotenv.dotenv_values", lambda *a, **k: {})
    monkeypatch.setenv("DASHSCOPE_KEY", "fake")
    entry.run(config, case.root, ["client_1"], live=True)
    args = dispatch.call_args.args
    runner = args[5](args[1][0])
    assert runner.question_time_limit == 120
    assert runner.solve_question.policy["request_timeout"] == 60
    assert runner.solve_question.policy["max_tokens_per_question"] == 3072
    assert runner.reflect.model is case.outer and runner.reflect.max_tokens == 16384
    assert config["work_max_tokens"] == 16384
    case.responses.append(
        httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": ANSWER}, "finish_reason": "stop"}],
                "usage": USAGE,
            },
        )
    )
    shared = SpreadsheetSolver(case.outer.inner, case.grader, 8192, 1000, 60)
    assert shared(case.client, case.question, case.root, 180).is_correct
    assert not case.requests[0]["stream"] and case.requests[0]["max_tokens"] == 8192
