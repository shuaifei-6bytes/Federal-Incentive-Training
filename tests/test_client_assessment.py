"""初始化评估不连接外部模型。覆盖版本切换、共享重试和真实工作簿判分。"""

import json
import shutil
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openpyxl import Workbook, load_workbook

from src.client.assessment import compression, runner
from src.client.assessment.__main__ import ROOT, _read, run
from src.client.assessment.grader import SpreadsheetGrader, excel_path, targets
from src.client.assessment.model import ChatModel, ModelError
from src.client.assessment.reflector import Reflector
from src.client.assessment.revisions import (
    TITLE,
    apply_edits as revise_skill,
    parse_edits,
)
from src.client.assessment.runner import (
    AssessmentRunner,
    QuestionResult,
    ReflectionResult,
    TokenUsage,
    load_questions,
)
from src.client.assessment.solver import apply_edits, recalculate
from src.client.client import Client
from src.client.training.runner import ModelResponse


LEGACY_ARCHIVE = ROOT / "records/能力解耦验证_100题表格任务/原Excel划分.zip"
if not (ROOT / "dataset/buyer/reflection").exists() and not LEGACY_ARCHIVE.exists():
    pytest.skip("Excel 评估数据未随仓库发布，请先准备 dataset/buyer 数据", allow_module_level=True)

DATA = excel_path(ROOT / "dataset/buyer/reflection")
INPUT = DATA / "inputs.jsonl"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def client():
    prompts = ROOT / "prompts/client/assessment"
    return Client(
        "c1",
        {"model": "test", "base_url": "https://example.invalid/v1"},
        INPUT,
        prompts / "work.md",
        prompts / "reflect.md",
        Path(),
        prompts / "compress.md",
        {},
    )


def answer(client, q, root, remaining):
    return QuestionResult(
        q["question_id"],
        feedback="目标区域共 1 格，1 格不符",
        token_usage=TokenUsage(4, 1, 2, 1),
    )


def addition(text, question=1):
    return {"op": "add", "question": question, "reason": "目标区域不符", "text": text}


def batch_of_errors(version=0):
    return [
        QuestionResult(
            str(i), feedback="目标区域共 1 格，1 格不符", skill_version=version
        )
        for i in range(5)
    ]


def revision(*edits):
    return json.dumps({"edits": edits}, ensure_ascii=False)


def test_five_mixed_edits_use_original_numbers_and_retain_other_rules(client):
    first = TITLE + "\n\n1. 甲\n2. 乙\n3. 丙\n4. 丁\n5. 戊"
    edits = [
        {"op": "delete", "target": 1, "question": 2, "reason": "越界"},
        dict(addition("改丙", 3), op="replace", target=3),
        addition("己", 4),
        dict(addition("改戊", 5), op="replace", target=5),
        addition("庚"),
    ]
    model = Mock()
    model.chat.return_value = ModelResponse(revision(*edits))
    result = Reflector(model, 1000)(client, batch_of_errors(1), first, 60)
    assert (
        result.skill_text == TITLE + "\n\n1. 乙\n2. 改丙\n3. 丁\n4. 改戊\n5. 己\n6. 庚"
    )
    assert result.edits == edits
    model.chat.return_value = ModelResponse(
        revision(*edits, addition("第六处")), TokenUsage(call_count=1)
    )
    with pytest.raises(ModelError, match="合计不得超过 5 处") as exc:
        Reflector(model, 1000)(client, batch_of_errors(1), first, 60)
    assert exc.value.token_usage.call_count == 1


def test_error_fields_and_patch_evidence_are_checked(client):
    batch = [
        QuestionResult("a", is_correct=True, feedback="0 格不符"),
        QuestionResult("b", error="规定时间内未完成"),
        QuestionResult("c", grader_error="重算超时"),
        QuestionResult(
            "d", error="模型输出被截断", trajectory="头" + "长" * 6000 + "尾"
        ),
        QuestionResult("e", execution_error="values 矩阵大小与区域不符"),
    ]
    model = Mock()
    model.chat.return_value = ModelResponse(revision(addition("核对矩阵大小", 5)))
    result = Reflector(model, 1000)(client, batch, "", 60)
    data = json.loads(model.chat.call_args.args[1][1]["content"])
    questions = data["questions"]
    assert data["first_skill"] == data["skill"] == ""
    assert (
        "INDEX" in data["allowed_functions"]
        and "FILTER" not in data["allowed_functions"]
    )
    assert [q["can_revise"] for q in questions] == [False, False, False, True, True]
    assert questions[1]["error"] == batch[1].error
    assert questions[2]["grader_error"] == batch[2].grader_error
    assert questions[4]["execution_error"] == batch[4].execution_error
    short = questions[3]["trajectory"]
    assert questions[3]["trajectory_clipped"] and short[0] == "头" and short[-1] == "尾"
    assert len(short) < len(batch[3].trajectory) == 6002
    assert result.skill_text == TITLE + "\n\n1. 核对矩阵大小"
    for q in (1, 2, 3, 6, True):
        with pytest.raises(ValueError, match="错题"):
            parse_edits(revision(addition("没有错题依据", q)), questions)
    with pytest.raises(ValueError, match="修复依据"):
        parse_edits(revision(dict(addition("缺依据", 4), reason="")), questions)


def test_no_rewrite_or_hidden_extra_rules(client):
    first = TITLE + "\n\n1. 核对范围"
    model = Mock()
    model.chat.return_value = ModelResponse(revision())
    reflect = Reflector(model, 1000)
    assert reflect(client, batch_of_errors(1), first, 60).skill_text == first
    old = dict(addition("修改"), op="replace", target=1)
    for invalid in (
        "整份新正文",
        revision(old, old),
        revision(dict(old, target=2)),
        revision(addition("增加一条\n2. 夹带第二条")),
        revision(addition("核对范围")),
    ):
        model.chat.return_value = ModelResponse(invalid)
        with pytest.raises(ModelError, match="反思修订无效"):
            reflect(client, batch_of_errors(1), first, 60)
    full = TITLE + "\n\n" + "\n".join(f"{i}. 规则{i}" for i in range(1, 11))
    model.chat.return_value = ModelResponse(revision(addition("第十一条")))
    with pytest.raises(ModelError, match="10 条"):
        reflect(client, batch_of_errors(1), full, 60)


def test_revision_log_links_question_but_not_skill(client, tmp_path):
    client.question_record = tmp_path
    model = Mock()
    model.chat.return_value = ModelResponse(revision(addition("核对范围", 2)))
    reflect = Reflector(model, 1000)
    batch = batch_of_errors()
    reply, failure, _ = AssessmentRunner(answer, reflect)._reflect_once(
        client, batch, "", 60, 1, time.monotonic() + 60
    )
    assert not failure
    logged = read(tmp_path / "reflection_1.json")["edits"]
    assert logged == [dict(addition("核对范围", 2), question_id=batch[1].question_id)]
    assert "目标区域不符" not in reply.skill_text


def test_assessment_uses_three_dedicated_prompts(monkeypatch, tmp_path):
    # 在创建客户端后拦截调度，不执行题目、不请求模型。
    dispatch = Mock()
    monkeypatch.setattr("src.client.assessment.__main__.run_assessments", dispatch)
    run(_read(ROOT / "configs/assessment.yaml"), tmp_path)
    clients = dispatch.call_args.args[1]
    assert len(clients) == 10
    folder = ROOT / "prompts/client/assessment"
    for c in clients:
        assert c.work_prompt == folder / "work.md"
        assert c.reflect_prompt == folder / "reflect.md"
        assert c.compress_prompt == folder / "compress.md"
        assert c.compress_prompt.read_text(encoding="utf-8").strip()
    config = _read(ROOT / "configs/assessment.yaml")
    config["server_assessment"]["work_prompt"] = "custom_work.md"
    run(config, tmp_path)
    assert all(
        c.work_prompt == ROOT / "custom_work.md" for c in dispatch.call_args.args[1]
    )


def test_no_error_keeps_blank_until_evidence_arrives(client, tmp_path):
    client.question_record = tmp_path
    model = Mock()
    model.chat.return_value = ModelResponse(revision())
    engine = AssessmentRunner(answer, Reflector(model, 1000))
    for version in (0, 3):
        client.client_skill = tmp_path / f"v{version}.md"
        (tmp_path / "v1.md").write_text("", encoding="utf-8")
        batch = [
            QuestionResult(str(i), is_correct=True, skill_version=version)
            for i in range(5)
        ]
        reply, failure, _ = engine._reflect_once(
            client, batch, "", 60, version + 1, time.monotonic() + 60
        )
        assert reply.skill_text == ""
        assert bool(failure) == (version == 3)


def test_compression_cannot_add_rules_or_rewrite_the_previous_version(
    client, monkeypatch, tmp_path
):
    client.question_record = tmp_path
    monkeypatch.setattr(compression, "count_skill_tokens", len)
    first = TITLE + "\n\n1. 不动的规则\n2. 待修订"
    patch = dict(addition("长" * 2001), op="replace", target=2)
    model = Mock()
    model.chat.side_effect = [
        ModelResponse(revision(patch)),
        ModelResponse(json.dumps({"texts": ["改写未动规则", "新增规则"]})),
        ModelResponse(json.dumps({"texts": ["缩短本轮修改"]})),
    ]
    result = Reflector(model, 1000)(client, batch_of_errors(1), first, 60)
    assert result.skill_text == TITLE + "\n\n1. 不动的规则\n2. 缩短本轮修改"
    assert result.edits == [dict(patch, text="缩短本轮修改")]
    assert read(tmp_path / "技能压缩_v2_1.json")["status"] == "failed"


@pytest.mark.parametrize("size", [1999, 2000])
def test_no_compression_within_limit(client, monkeypatch, size):
    # 用固定计数器模拟正文长度，测试不依赖联网下载词表。
    monkeypatch.setattr(compression, "count_skill_tokens", len)
    prefix = TITLE + "\n\n1. "
    text = "测" * (size - len(prefix))
    model = Mock()
    model.chat.return_value = ModelResponse(
        revision(addition(text)), TokenUsage(output_tokens=5000)
    )
    result = Reflector(model, 16384)(client, batch_of_errors(), "", 60)
    assert result.skill_text == prefix + text
    model.chat.assert_called_once()


def test_only_current_edits_can_be_compressed(client, monkeypatch, tmp_path):
    monkeypatch.setattr(compression, "count_skill_tokens", len)
    client.question_record = tmp_path
    client.compress_prompt = tmp_path / "compress.md"
    client.compress_prompt.write_text("外部压缩提示词", encoding="utf-8")
    first = TITLE + "\n\n1. 保留首版规则"
    (tmp_path / "v1.md").write_text(first, encoding="utf-8")
    client.client_skill = tmp_path / "v3.md"
    previous = first + "\n2. 保留已有补充"
    original, revised = "甲" * 2011, "乙" * 2001
    accepted = "精简本轮修订"
    model = Mock()
    model.chat.side_effect = [
        ModelResponse(
            revision(addition(original)), TokenUsage(output_tokens=1556, call_count=1)
        ),
        ModelResponse(json.dumps({"texts": [revised]}), TokenUsage(call_count=1)),
        ModelError("模型输出被截断", TokenUsage(output_tokens=4096, call_count=1)),
        ModelResponse(json.dumps({"texts": [accepted]}), TokenUsage(call_count=1)),
    ]
    result = Reflector(model, 16384)(client, batch_of_errors(3), previous, 60)
    assert result.skill_text == previous + "\n3. " + accepted
    assert result.edits == [addition(accepted)]
    inputs = json.loads(model.chat.call_args_list[0].args[1][1]["content"])
    assert inputs["first_skill"] == first and inputs["skill"] == previous
    assert result.token_usage == TokenUsage(output_tokens=5652, call_count=4)
    assert len(model.chat.call_args_list) == 4
    for call, text, target in zip(
        model.chat.call_args_list[1:],
        [original, revised, revised],
        [1500, 1200, 900],
        strict=True,
    ):
        actual_client, messages, output_limit, _ = call.args
        assert actual_client is client
        assert messages[0] == {"role": "system", "content": "外部压缩提示词"}
        full = previous + "\n3. " + text
        assert json.loads(messages[1]["content"]) == {
            "skill": full,
            "texts": [text],
            "current_tokens": len(full),
            "max_tokens": 2000,
            "target_tokens": target,
        }
        assert output_limit == compression.COMPRESS_MAX_TOKENS > 2000
    assert read(tmp_path / "技能压缩_v4_2.json")["status"] == "failed"
    assert read(tmp_path / "技能压缩_v4_3.json")["status"] == "completed"


def test_persistent_overflow_never_publishes_skill(client, monkeypatch, tmp_path):
    monkeypatch.setattr(compression, "count_skill_tokens", len)
    text = "长" * 2100
    draft = TITLE + "\n\n1. " + text
    model = Mock()
    model.chat.side_effect = [
        ModelResponse(revision(addition(text)), TokenUsage(call_count=1)),
        *[
            ModelResponse(json.dumps({"texts": [text]}), TokenUsage(call_count=1))
            for _ in compression.COMPRESSION_TARGETS
        ],
    ]
    result = AssessmentRunner(answer, Reflector(model, 16384)).run(
        INPUT, client, 60, 4, tmp_path
    )
    assert not result.completed and "仍未取得完整合规正文" in result.error
    assert result.successful_reflections == 0 and result.completed_questions == 5
    assert not result.skill_path.exists() and not (tmp_path / "v1.md").exists()
    assert model.chat.call_count == 1 + len(compression.COMPRESSION_TARGETS)
    assert result.token_usage.call_count == 5 + model.chat.call_count
    copies = list((tmp_path / "records").glob("压缩后技能_*.md"))
    assert len(copies) == len(compression.COMPRESSION_TARGETS)
    assert all(p.read_text(encoding="utf-8") == draft for p in copies)


@pytest.mark.parametrize("timeouts", [set(), {1, 2}, {2, 5}, {4, 5}])
def test_batches_and_shared_retries(tmp_path, client, timeouts):
    solved, attempts = [], []

    def solve(c, q, root, remaining):
        solved.append((q["question_id"], c.client_skill.read_text(encoding="utf-8")))
        return answer(c, q, root, remaining)

    def reflect(c, items, skill, remaining):
        batch = len(solved) // 5
        assert len(items) == 5
        assert [x.question_id for x in items] == [x[0] for x in solved[-5:]]
        assert all(x.skill_version == batch - 1 for x in items)
        assert skill == solved[-1][1]
        attempts.append(batch)
        if len(attempts) in timeouts:
            raise TimeoutError()
        return ReflectionResult(f"v{batch}", TokenUsage(10, 1, 3, 1))

    result = AssessmentRunner(solve, reflect).run(INPUT, client, 60, 4, tmp_path)
    assert result.completed and not result.error and result.successful_reflections == 4
    assert result.reflection_calls == len(attempts) == 4 + len(timeouts)
    assert [x[0] for x in solved] == [q["question_id"] for q in load_questions(INPUT)]
    assert [x[1] for x in solved] == [
        v for v in ("", "v1", "v2", "v3") for _ in range(5)
    ]
    assert result.skill_path.read_text(encoding="utf-8") == "v4"
    assert client.client_skill is None
    usage = read(result.token_path)
    assert usage["status"] == "completed" and usage["call_count"] == 20 + len(attempts)
    assert usage["input_tokens"] == 120 and usage["cached_input_tokens"] == 24
    for index in range(1, len(attempts) + 1):
        record = read(tmp_path / "records" / f"reflection_{index}.json")
        assert record["timeout"] == (index in timeouts)
        assert record["batch"] == attempts[index - 1]
    assert len(list((tmp_path / "records").glob("buyer*.json"))) == 20
    with pytest.raises(FileExistsError):
        AssessmentRunner(solve, reflect).run(INPUT, client, 60, 4, tmp_path)


@pytest.mark.parametrize("when, calls, answered", [(1, 3, 5), (4, 6, 20)])
def test_third_timeout_cannot_publish(tmp_path, client, when, calls, answered):
    def reflect(c, items, skill, remaining):
        if items[0].skill_version + 1 >= when:
            raise TimeoutError()
        return ReflectionResult("partial")

    result = AssessmentRunner(answer, reflect).run(INPUT, client, 60, 4, tmp_path)
    assert not result.completed and not result.skill_path.exists()
    assert result.reflection_calls == calls and result.completed_questions == answered
    assert result.successful_reflections == when - 1
    assert read(result.token_path)["status"] == "incomplete"
    assert (tmp_path / f"v{when - 1}.md").exists()


@pytest.mark.parametrize("empty", [False, True])
def test_other_failures_are_not_timeout_retries(client, tmp_path, empty):
    def reflect(*args):
        if empty:
            return ReflectionResult(" ")
        raise ValueError("bad response")

    result = AssessmentRunner(answer, reflect).run(INPUT, client, 60, 4, tmp_path)
    assert not result.completed and result.reflection_calls == 1
    assert result.completed_questions == 5 and not result.skill_path.exists()


def test_late_final_reply_is_rejected(client, tmp_path, monkeypatch):
    clock = [0]
    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def reflect(c, items, skill, remaining):
        clock[0] += 1
        return ReflectionResult("draft")

    result = AssessmentRunner(answer, reflect).run(INPUT, client, 4, 4, tmp_path)
    assert not result.completed and not result.skill_path.exists()
    assert result.reflection_calls == 4 and result.successful_reflections == 3
    assert "总时限" in result.error


def test_invalid_data_cannot_reach_solver(tmp_path, client):
    rows = load_questions(INPUT)
    path = tmp_path / "input.jsonl"
    for invalid in (
        rows[:-1],
        rows[:-1] + [rows[0]],
        rows[:-1] + [dict(rows[-1], golden_xlsx="secret")],
    ):
        path.write_text("\n".join(map(json.dumps, invalid)), encoding="utf-8")
        with pytest.raises(ValueError):
            load_questions(path)


def test_question_failures_continue_and_reach_reflection(tmp_path, client):
    seen = []

    def broken(c, q, root, remaining):
        return QuestionResult(q["question_id"], grader_error="bad input")

    def reflect(c, results, skill, remaining):
        seen.extend(results)
        return ReflectionResult(f"v{results[0].skill_version + 1}")

    result = AssessmentRunner(broken, reflect).run(INPUT, client, 20, 4, tmp_path)
    summary = read(tmp_path / "records" / "summary.json")
    assert result.completed and result.successful_reflections == 4
    assert result.completed_questions == 0
    assert summary["attempted_questions"] == 20
    assert len(summary["failed_questions"]) == 20
    assert len(seen) == 20 and all(x.grader_error == "bad input" for x in seen)


def test_timeout_and_partial_trajectory_are_saved(tmp_path, client):
    limits = []

    def solve(c, q, root, remaining):
        limits.append(remaining)
        if q["question_id"].endswith("0001"):
            raise TimeoutError("模型请求超时")
        if q["question_id"].endswith("0002"):
            raise ModelError(
                "模型输出被截断",
                TokenUsage(output_tokens=16384, call_count=1),
                partial_content="部分轨迹",
            )
        return answer(c, q, root, remaining)

    seen = []

    def reflect(c, results, skill, remaining):
        seen.extend(results)
        return ReflectionResult(f"v{results[0].skill_version + 1}")

    result = AssessmentRunner(solve, reflect, question_time_limit=30).run(
        INPUT, client, None, 4, tmp_path
    )
    summary = read(tmp_path / "records" / "summary.json")
    assert result.completed and result.completed_questions == 18
    assert summary["failed_questions"] == [
        "buyer_reflection_0001",
        "buyer_reflection_0002",
    ]
    assert all(limit <= 30 for limit in limits)
    first = read(tmp_path / "records" / "buyer_reflection_0001.json")
    second = read(tmp_path / "records" / "buyer_reflection_0002.json")
    assert first["error"] == "规定时间内未完成"
    assert second["error"] == "模型输出被截断"
    assert second["trajectory"] == "部分轨迹"
    assert seen[0].error == "规定时间内未完成"
    assert seen[1].trajectory == "部分轨迹"


def test_concurrent_clients_have_separate_attempt_budgets(experiment_root, client):
    counts = {"c1": 0, "c2": 0}

    def reflect(c, results, skill, remaining):
        counts[c.client_id] += 1
        if c.client_id == "c1" or counts[c.client_id] <= 2:
            raise TimeoutError()
        return ReflectionResult(f"{c.client_id}-{results[0].skill_version + 1}")

    failed, passed = runner.run_assessments(
        INPUT,
        [client, replace(client, client_id="c2")],
        30,
        4,
        experiment_root / "skills",
        lambda _: AssessmentRunner(answer, reflect),
        records_root=experiment_root / "records",
    )
    assert counts == {"c1": 3, "c2": 6}
    assert not failed.completed and not failed.skill_path.exists()
    assert passed.completed and passed.skill_text == "c2-4"
    assert passed.completed_questions == 20


def test_offline_uses_separate_artifacts(monkeypatch, experiment_root):
    def forbidden(*a, **k):
        pytest.fail("离线模式不应读取密钥或调用 API")

    monkeypatch.setattr("dotenv.dotenv_values", forbidden)
    monkeypatch.setattr("src.client.assessment.__main__.ChatModel", forbidden)
    config = _read(ROOT / "configs/assessment.yaml")
    (out,) = run(config, experiment_root, ["client_2"])
    assert out.completed and out.skill_path.is_relative_to(
        experiment_root / "records/simulations"
    )
    assert read(out.token_path)["is_example"] and out.token_usage.call_count == 0
    assert len(list(experiment_root.rglob("output.xlsx"))) == 20


@pytest.fixture
def experiment_root():
    # Windows 沙箱下 pytest 的默认临时路径加上完整实验结构可能超过 260 字符。
    with TemporaryDirectory(dir=ROOT, prefix=".assessment-test-") as folder:
        yield Path(folder)


def test_gateway_and_end_to_end_without_network(monkeypatch, experiment_root):
    tmp_path = experiment_root
    queries, reflections = [], []

    def provider(request):
        body = json.loads(request.content)
        assert "extra_body" not in body and body["enable_thinking"] is False
        assert body["model"] and not body["stream"]
        prompt = body["messages"][-1]["content"]
        assert "golden.xlsx" not in prompt and "golden_xlsx" not in prompt
        assert "buyer_validation" not in prompt and "test-secret" not in prompt
        data = json.loads(prompt)
        if "questions" in data:
            reflections.append(data)
            if len(reflections) in (2, 5):
                return httpx.Response(504)
            text = revision(addition(f"修复第 {data['version'] + 1} 批错误"))
        else:
            queries.append(data)
            text = json.dumps({"edits": [{**t, "value": 123} for t in data["targets"]]})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 4,
                    "prompt_tokens_details": {"cached_tokens": 3},
                },
            },
        )

    transport = httpx.MockTransport(provider)
    monkeypatch.setenv("DASHSCOPE_KEY", "test-secret")
    monkeypatch.setattr("dotenv.dotenv_values", lambda *a, **k: {})
    monkeypatch.setattr(
        "src.client.assessment.__main__.ChatModel",
        lambda key, limit: ChatModel(key, limit, transport=transport),
    )
    config = _read(ROOT / "configs/assessment.yaml")
    (result,) = run(config, tmp_path, ["client_1"], live=True)
    versions = [""]
    for i in range(1, 5):
        versions.append(revise_skill(versions[-1], [addition(f"修复第 {i} 批错误")]))
    assert result.completed and result.skill_text == versions[4], result.error
    assert len(queries) == 20 and len(reflections) == 6
    assert [q["skill"] for q in queries] == [v for v in versions[:4] for _ in range(5)]
    assert reflections[1] == reflections[2] and reflections[4] == reflections[5]
    assert all(len(batch["questions"]) == 5 for batch in reflections)
    assert [batch["version"] for batch in reflections] == [0, 1, 1, 2, 3, 3]
    assert all(batch["first_skill"] == versions[1] for batch in reflections[1:])
    assert all(
        q["feedback"] and not q["execution_error"]
        for batch in reflections
        for q in batch["questions"]
    )
    assert len(queries[18]["targets"]) == 3
    assert queries[11]["targets"] == [{"sheet": "Sheet1", "range": "G2:I7"}]
    assert len(list(tmp_path.rglob("output.xlsx"))) == 20
    assert result.token_usage == TokenUsage(240, 72, 96, 26)
    assert all(
        "test-secret" not in p.read_text(encoding="utf-8")
        for p in tmp_path.rglob("*.json")
    )


def test_model_errors_do_not_echo_response_or_key(client):
    for status, expected in [(401, ModelError), (408, TimeoutError)]:
        model = ChatModel(
            "hidden-key",
            5,
            transport=httpx.MockTransport(
                lambda r: httpx.Response(status, text="hidden-body")
            ),
        )
        with pytest.raises(expected) as exc:
            model.chat(client, [], 100, 5)
        assert "hidden" not in str(exc.value)


def test_formula_fill_and_restricted_operations():
    wb = Workbook()
    ws = wb.active
    group = targets({"answer_position": "B2:C3"}, wb.sheetnames)

    def edit(**kwargs):
        apply_edits(wb, group, json.dumps({"edits": [{"sheet": ws.title, **kwargs}]}))

    edit(range="B2:B3", formula="=A2+$A$1")
    assert ws["B3"].value == "=A3+$A$1"
    edit(range="C2:C3", values=[[42], [None]])
    assert ws["C2"].value == 42 and ws["C3"].value is None
    for bad in [
        {"range": "C2:D3", "value": 1},
        {"range": "B2", "value": "=A1"},
        {"range": "B2", "formula": "=WEBSERVICE(A1)"},
        {"range": "B2", "formula": "='[external.xlsx]sheet'!A1"},
        {"range": "B2", "values": [[1, 2]]},
        {"range": "B2", "code": "print(1)"},
    ]:
        with pytest.raises(ValueError):
            edit(**bad)


def test_grading_real_multisheet_ranges(tmp_path):
    q = load_questions(INPUT)[18]
    grader = SpreadsheetGrader(DATA / "train.jsonl")
    source = DATA / Path(q["init_xlsx"]).parent / "golden.xlsx"
    path = tmp_path / "output.xlsx"
    shutil.copyfile(source, path)
    assert grader.grade(q, path)[0]
    wb = load_workbook(path)
    wb["Sheet3"]["A50"] = "deliberately different"
    wb.save(path)
    assert not grader.grade(q, path)[0]


@pytest.mark.skipif(not shutil.which("soffice"), reason="需要本地 LibreOffice")
def test_recalculated_formula_and_merged_cells(tmp_path):
    q = load_questions(INPUT)[14]
    wb = load_workbook(DATA / q["init_xlsx"], keep_links=False)
    group = targets(q, wb.sheetnames)
    apply_edits(
        wb,
        group,
        json.dumps(
            {
                "edits": [
                    {
                        "sheet": "Deal 8",
                        "range": "J23:N23",
                        "formula": '=IF(I12="","",I12)',
                    }
                ]
            }
        ),
    )
    output = tmp_path / "output.xlsx"
    recalculate(wb, output, time.monotonic() + 60)
    assert SpreadsheetGrader(DATA / "train.jsonl").grade(q, output)[0]
