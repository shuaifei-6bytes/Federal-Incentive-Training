"""使用临时工作簿和内存 HTTP 响应检查反思反馈，不调用模型服务。"""

import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from openpyxl import Workbook

from src.client.assessment import __main__ as entry
from src.client.assessment.grader import SpreadsheetGrader
from src.client.assessment.model import ChatModel


def _book(path, sheets):
    book = Workbook()
    book.remove(book.active)
    for name, cells in sheets.items():
        sheet = book.create_sheet(name)
        for address, value in cells.items():
            sheet[address] = value
    book.save(path)
    book.close()


def _questions(folder, area, count=1):
    question = dict(
        id=1,
        instruction="填写目标区域",
        answer_sheet="Sheet",
        answer_position=area,
        init_xlsx="init.xlsx",
    )
    rows = [dict(question, question_id=f"q{i}") for i in range(count)]
    for file, extra in (
        ("inputs.jsonl", {}),
        ("train.jsonl", {"golden_xlsx": "golden.xlsx"}),
    ):
        (folder / file).write_text(
            "".join(json.dumps({**q, **extra}) + "\n" for q in rows), encoding="utf-8"
        )
    return rows[0]


def test_exact_locations_types_and_no_reference_values(tmp_path):
    question = _questions(tmp_path, "B1:B10,'Other sheet'!B1")
    gold = {
        "B1": 981731,
        "B2": 981732,
        "B3": 1234,
        "B4": 981734,
        "B5": "private text",
        "B6": 981736,
        "B7": "private missing",
        "B8": 981738,
        "B9": date(2020, 1, 1),
        "B10": 3.14159,
    }
    _book(tmp_path / "golden.xlsx", {"Sheet": gold, "Other sheet": {"B1": 981739}})
    output = tmp_path / "output.xlsx"
    _book(
        output,
        {
            "Sheet": {
                "B1": 1,
                "B2": 2,
                "B3": "1,234",
                "B4": 4,
                "B5": "other text",
                "B6": "abc",
                "B8": "#DIV/0!",
                "B9": date(2024, 2, 1),
                "B10": 3.1416,
            },
            "Other sheet": {"B1": 0},
        },
    )

    answers = tmp_path / "train.jsonl"
    summary = "目标区域共 11 格，9 格不符"
    assert SpreadsheetGrader(answers).grade(question, output) == (False, summary)
    ok, feedback = SpreadsheetGrader(answers, cell_feedback=True).grade(
        question, output
    )
    assert not ok
    assert feedback.splitlines() == [
        summary,
        "'Sheet'!B1:B2、'Sheet'!B4：数值不匹配",
        "'Sheet'!B5：文本不匹配",
        "'Sheet'!B6：数据类型不匹配",
        "'Sheet'!B7：预测结果为空",
        "'Sheet'!B8：公式计算错误 #DIV/0!",
        "'Sheet'!B9：日期或时间不匹配",
        "'Other sheet'!B1：数值不匹配",
    ]


def test_missing_sheet_does_not_hide_other_errors(tmp_path):
    question = _questions(tmp_path, "Missing!A1:A2,Sheet!A1")
    _book(tmp_path / "golden.xlsx", {"Sheet": {"A1": 42}, "Missing": {}})
    output = tmp_path / "output.xlsx"
    _book(output, {"Sheet": {"A1": 10}})
    answers = tmp_path / "train.jsonl"
    assert SpreadsheetGrader(answers).grade(question, output) == (
        False,
        "缺少目标工作表",
    )
    ok, feedback = SpreadsheetGrader(answers, cell_feedback=True).grade(
        question, output
    )
    assert not ok
    assert feedback.splitlines() == [
        "目标区域共 3 格，3 格不符",
        "'Missing'!A1:A2：缺少目标工作表",
        "'Sheet'!A1：数值不匹配",
    ]


def test_training_request_receives_locations_and_reuses_heading(monkeypatch):
    # 短临时路径避免 Windows 下四层产物目录超长。
    with TemporaryDirectory(dir=entry.ROOT, prefix=".feedback-") as temp:
        folder = Path(temp)
        _questions(folder, "B1:B2", 20)
        _book(folder / "init.xlsx", {"Sheet": {}})
        _book(folder / "golden.xlsx", {"Sheet": {"B1": 7, "B2": "PRIVATE_REFERENCE"}})
        spec = dict(
            model="offline",
            base_url="https://example.invalid",
            api_key_env="TEST_KEY",
            extra_body={"thinking": {"type": "disabled"}},
            reflection_data_path=str(folder / "inputs.jsonl"),
        )
        clients = folder / "clients.json"
        clients.write_text(json.dumps({"clients": {"c": spec}}), encoding="utf-8")
        config = entry._read(entry.ROOT / "configs/assessment.yaml")
        config.update(clients=str(clients), answers=str(folder / "train.jsonl"))
        title = "# Excel 解题规则"
        reflections, work = [], []

        def provider(request):
            body = json.loads(request.content)
            raw = body["messages"][-1]["content"]
            assert all(
                s not in raw
                for s in ("PRIVATE_REFERENCE", "golden.xlsx", "golden_xlsx")
            )
            data = json.loads(raw)
            if "questions" in data:
                reflections.append(data)
                content = title
            else:
                work.append(data["skill"])
                content = '{"edits":[{"sheet":"Sheet","range":"B1","value":7}]}'
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": content}, "finish_reason": "stop"}
                    ]
                },
            )

        monkeypatch.setenv("TEST_KEY", "offline")
        monkeypatch.setattr("dotenv.dotenv_values", lambda *a, **k: {})
        monkeypatch.setattr(
            entry,
            "ChatModel",
            lambda key, timeout: ChatModel(
                key, timeout, transport=httpx.MockTransport(provider)
            ),
        )
        (result,) = entry.run(config, folder, live=True)
        assert (
            result.completed and result.skill_path.read_text(encoding="utf-8") == title
        )
        assert work == [""] * 5 + [title] * 15
        assert len(reflections) == 4
        for batch in reflections:
            assert len(batch["questions"]) == 5
            for q in batch["questions"]:
                assert q["can_revise"]
                assert (
                    q["feedback"]
                    == "目标区域共 2 格，1 格不符\n'Sheet'!B2：预测结果为空"
                )
