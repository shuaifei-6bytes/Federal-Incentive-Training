"""服务器评估全程离线。用可控作答验证真实工作簿、反事实得分和续评。"""

import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
import yaml
from openpyxl import load_workbook

from src.client.assessment.grader import excel_path
from src.client.assessment.model import ChatModel
from src.client.assessment.runner import QuestionResult, TokenUsage, create_example
from src.client.training.runner import ModelResponse
from src.server.assessment import calculate_reflect_scores, load_scores, run_assessment
from src.server.assessment import runner
from src.server.server import ClientRecord, Server


LEGACY_ARCHIVE = runner.ROOT / "records/能力解耦验证_100题表格任务/原Excel划分.zip"
if not (runner.ROOT / "dataset/buyer/validation").exists() and not LEGACY_ARCHIVE.exists():
    pytest.skip("Excel 评估数据未随仓库发布，请先准备 dataset/buyer 数据", allow_module_level=True)

DATA = excel_path(runner.ROOT / "dataset/buyer/validation")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_formula_uses_common_denominator_and_penalizes_regressions():
    baseline = {"rare": 0, "common": 0, "lost": 1, "same": 1}
    rows = {
        f"c{i}": {
            "same": 1,
            "rare": int(i == 1),
            "lost": int(i != 3),
            "common": int(2 <= i <= 6),
        }
        for i in range(1, 11)
    }
    report = calculate_reflect_scores(baseline, rows)
    w = math.sqrt(6 / 50)
    assert report.discriminative
    assert report.questions["common"]["k"] == 5
    assert report.questions["common"]["weight"] == pytest.approx(w)
    assert report.questions["same"]["weight"] == 0
    assert report.weight_sum == pytest.approx(2 + w)
    assert report.clients["c1"]["reflect_score"] == pytest.approx(1 / (2 + w))
    assert report.clients["c2"]["reflect_score"] == pytest.approx(w / (2 + w))
    assert report.clients["c3"]["raw_score"] == pytest.approx((w - 1) / (2 + w))
    assert report.clients["c3"]["reflect_score"] == 0
    assert report.clients["c3"]["unchanged_questions"] == 2


def test_no_changes_and_all_improved():
    rows = {str(i): {"q": 1} for i in range(10)}
    report = calculate_reflect_scores({"q": 1}, rows)
    assert not report.discriminative and report.weight_sum == 0
    assert all(r["reflect_score"] == 0 for r in report.clients.values())
    report = calculate_reflect_scores({"q": 0}, rows)
    assert report.questions["q"]["weight"] == pytest.approx(0.1)
    assert all(r["reflect_score"] == 1 for r in report.clients.values())


@pytest.mark.parametrize("row", [{}, {"z": 1}, {"q": None}, {"q": 2}, {"q": "0"}])
def test_reject_missing_or_invalid_answers(row):
    with pytest.raises(ValueError):
        calculate_reflect_scores({"q": 1}, {"a": row})


@pytest.fixture
def experiment(monkeypatch):
    # 保持临时路径足够短，Windows 下也能写入每题的工作簿。
    with TemporaryDirectory(dir=runner.ROOT, prefix=".server-test-") as folder:
        root = Path(folder)
        config = yaml.safe_load(
            (runner.ROOT / "configs/assessment.yaml").read_text(encoding="utf-8")
        )
        options = config["server_assessment"]
        models = {"c1": "model1", "c2": "model2"}
        clients = {cid: {"model": model} for cid, model in models.items()}
        clients["c1"]["exec_score"] = 0.7
        config["clients"] = root / "clients.yaml"
        config["clients"].write_text(
            yaml.safe_dump({"clients": clients}), encoding="utf-8"
        )
        skills = create_example(root / "skills", models, "test")
        for name, key in [("inputs.jsonl", "inputs"), ("validation.jsonl", "answers")]:
            lines = (DATA / name).read_text(encoding="utf-8").splitlines()
            options[key] = root / name
            options[key].write_text(
                lines[68] + "\n" + lines[75] + "\n", encoding="utf-8"
            )
        for qid in ("359-21", "178-22"):
            shutil.copytree(DATA / "spreadsheets" / qid, root / "spreadsheets" / qid)
        monkeypatch.setattr(runner, "VALIDATION_SIZE", 2)

        def forbidden(*args, **kwargs):
            pytest.fail("离线测试不得读取密钥或连接真实服务")

        monkeypatch.setattr(runner, "ChatModel", forbidden)
        monkeypatch.setattr("dotenv.dotenv_values", forbidden)
        yield root, config, skills


class ScriptedModel:
    """只看作答端题面，按题意构造两个有效操作，使不同组各出现一次改善、退步。"""

    def __init__(self):
        self.calls = []

    def chat(self, session, messages, max_tokens, remaining):
        assert [msg["role"] for msg in messages] == ["system", "user"]
        assert "golden" not in messages[1]["content"]
        data = json.loads(messages[1]["content"])
        self.calls.append(
            (session.client_model["model"], messages[0]["content"], data["skill"])
        )
        target = data["targets"][0]
        rows = data["workbook"][0]["rows"]
        skill = data["skill"]
        if target["sheet"] == "Delete" and "c1" in skill:
            values = [list(row.values()) for row in rows]
            kept = [row for row in values if row[1] not in ("STATIONERY", "VEGETABLES")]
            edit = {
                **target,
                "values": kept + [[None, None]] * (len(values) - len(kept)),
            }
        elif target["sheet"] == "Sheet2" and "c2" not in skill:
            assert data["workbook"][1]["sheet"] == "Sheet2"
            assert not data["workbook"][1]["rows"]
            values = [list(r.values()) for r in rows]
            selected = [
                r
                for r in values[1:]
                if r[1] == "TELIVISION" or r[2] in ("CLASS III", "CLASS IV")
            ]
            edit = {
                "sheet": "Sheet2",
                "range": "A2:C7",
                "values": [values[0], *selected],
            }
        else:
            edit = {**target, "value": "deliberately incorrect"}
        return ModelResponse(json.dumps({"edits": [edit]}))


def test_workbooks_and_resume(experiment, monkeypatch):
    root, config, skills = experiment
    model = ScriptedModel()
    monkeypatch.setattr(runner, "OfflineModel", lambda: model)
    output = run_assessment(config, skills, root)
    assert output == root / "records/simulations/assessment/scores/test"
    assert len(model.calls) == 6
    assert len({(m, p) for m, p, _ in model.calls}) == 1
    assert [s for _, _, s in model.calls[:2]] == ["", ""]
    assert len(list(output.rglob("output.xlsx"))) == 6
    original = load_workbook(root / "spreadsheets/178-22/init.xlsx")
    assert original.sheetnames == ["Sheet1"]
    original.close()
    report = read(output / "scores.json")
    assert report["simulation"] and report["discriminative"]
    assert report["baseline_accuracy"] == 0.5
    c1, c2 = report["clients"].values()
    assert (c1["improved_questions"], c1["accuracy"], c1["reflect_score"]) == (
        1,
        1,
        0.5,
    )
    assert (c2["degraded_questions"], c2["accuracy"], c2["reflect_score"]) == (1, 0, 0)
    assert c1["exec_score"] == 0.7 and c2["exec_score"] is None
    assert read(output / "token_usage.json")["total"]["call_count"] == 0
    server = Server({}, Path(), Path(), Path())
    with pytest.raises(ValueError, match="真实评估"):
        load_scores(server, output / "scores.json")
    run_assessment(config, skills, root)
    assert len(model.calls) == 6
    (skills / "c1/skill.md").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        run_assessment(config, skills, root)
    assert len(model.calls) == 6


def test_failed_question_retried_and_cached_answers_not_repeated(
    experiment, monkeypatch
):
    root, config, skills = experiment
    counts = {}

    def solve(session, q, folder, remaining):
        key = (session.question_record.name, q["question_id"])
        counts[key] = counts.get(key, 0) + 1
        if key == ("c1", "buyer_validation_0069"):
            if counts[key] == 1:
                error = TimeoutError("timeout")
                error.token_usage = TokenUsage(call_count=1)
                raise error
            if counts[key] == 2:
                return QuestionResult(
                    key[1], grader_error="recalc", token_usage=TokenUsage(10, 2, 3, 1)
                )
        return QuestionResult(
            key[1], execution_error="无效操作", token_usage=TokenUsage(10, 2, 3, 1)
        )

    monkeypatch.setattr(runner, "SpreadsheetSolver", lambda *a: solve)
    with pytest.raises(RuntimeError, match="未完成"):
        run_assessment(config, skills, root)
    output = root / "records/simulations/assessment/scores/test"
    assert not (output / "scores.json").exists()
    path = output / "c1/buyer_validation_0069.json"
    assert read(path)["is_correct"] is None
    run_assessment(config, skills, root)
    assert sorted(counts.values()) == [1, 1, 1, 1, 1, 3]
    assert read(path)["attempts"] == 3 and read(path)["is_correct"] is False
    assert read(output / "token_usage.json")["total"]["call_count"] == 8
    assert not read(output / "scores.json")["discriminative"]


def test_live_rejects_examples_before_loading_credentials(experiment):
    root, config, skills = experiment
    with pytest.raises(ValueError, match="示例"):
        run_assessment(config, skills, root, live=True)
    assert not (root / "records").exists()


def test_server_gateway_uses_one_model_and_never_sends_answers(experiment, monkeypatch):
    """用内存 HTTP 传输检查请求结构，模型、凭据、响应都是测试替身。"""
    root, config, skills = experiment
    for path in skills.glob("*/token_usage.json"):
        info = dict(read(path), status="completed", is_example=False)
        path.write_text(json.dumps(info), encoding="utf-8")
    server_path = root / "server.yaml"
    spec = {
        "model": "fake-evaluator",
        "base_url": "https://test.invalid/v1",
        "api_key_env": "MOCK_TEST_KEY",
    }
    server_path.write_text(yaml.safe_dump({"server": spec}), encoding="utf-8")
    config["server_assessment"]["server"] = server_path
    monkeypatch.setenv("MOCK_TEST_KEY", "dummy-test-key")
    received = []

    def provider(request):
        body = json.loads(request.content)
        assert body["model"] == "fake-evaluator" and body["temperature"] == 0
        assert (
            b"golden" not in request.content
            and b"dummy-test-key" not in request.content
        )
        data = json.loads(body["messages"][-1]["content"])
        received.append(data["skill"])
        content = json.dumps({"edits": [{**data["targets"][0], "value": "test"}]})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            },
        )

    monkeypatch.setattr(
        runner,
        "ChatModel",
        lambda key, timeout: ChatModel(
            key, timeout, transport=httpx.MockTransport(provider)
        ),
    )
    output = run_assessment(config, skills, root, live=True)
    assert received[:2] == ["", ""] and len(received) == 6
    assert all("c1" in s for s in received[2:4]) and all(
        "c2" in s for s in received[4:]
    )
    assert read(output / "token_usage.json")["total"] == {
        "input_tokens": 60,
        "output_tokens": 18,
        "cached_input_tokens": 0,
        "call_count": 6,
    }
    assert all(
        "dummy-test-key" not in p.read_text(encoding="utf-8")
        for p in output.rglob("*.json")
    )


def test_import_scores_checks_whole_roster_before_writing(tmp_path):
    server = Server({}, Path(), Path(), Path())
    server.clients = {
        cid: ClientRecord(cid, {"model": cid}, exec_score=0.3) for cid in ("a", "b")
    }
    path = tmp_path / "scores.json"
    rows = {
        "a": {"model": "a", "exec_score": 0.7, "reflect_score": 0.4},
        "b": {"model": "wrong", "exec_score": None, "reflect_score": 0.2},
    }
    record = {"status": "completed", "simulation": False, "clients": rows}
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="模型不匹配"):
        load_scores(server, path)
    assert server.clients["a"].reflect_score is None
    rows["b"]["model"] = "b"
    path.write_text(json.dumps(record), encoding="utf-8")
    load_scores(server, path)
    assert server.clients["a"].reflect_score == 0.4
    assert server.clients["a"].exec_score == 0.7
    assert server.clients["b"].exec_score == 0.3
