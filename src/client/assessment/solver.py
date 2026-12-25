"""Excel 作答。模型只能提交目标区域内的声明式操作，不执行模型生成的程序。"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import load_workbook
from openpyxl.cell.cell import MergedCell
from openpyxl.utils.exceptions import IllegalCharacterError
from openpyxl.formula import Tokenizer
from openpyxl.formula.tokenizer import TokenizerError
from openpyxl.formula.translate import Translator, TranslatorError
from openpyxl.utils import get_column_letter

from .grader import Target, targets
from .runner import QuestionResult


# 仅允许本工作簿中的常用计算函数。外部文件、宏、DDE 和网络函数不开放。
FUNCTIONS = frozenset(
    """
ABS AND AVERAGE AVERAGEIF AVERAGEIFS CEILING CHAR CHOOSE CLEAN CODE COLUMN COLUMNS
CONCAT CONCATENATE COUNT COUNTA COUNTBLANK COUNTIF COUNTIFS DATE DATEDIF DATEVALUE
DAY DAYS EDATE EOMONTH EXACT FALSE FIND FLOOR HLOOKUP HOUR IF IFERROR IFNA IFS
INDEX INT ISBLANK ISERR ISERROR ISNA ISNUMBER ISTEXT LARGE LEFT LEN LOOKUP LOWER
MATCH MAX MEDIAN MID MIN MINUTE MOD MONTH NOT OFFSET OR PROPER RANK REPLACE REPT
RIGHT ROUND ROUNDDOWN ROUNDUP ROW ROWS SEARCH SECOND SIGN SMALL SUBSTITUTE SUBTOTAL
SUM SUMIF SUMIFS SUMPRODUCT TEXT TEXTJOIN TIME TIMEVALUE TODAY TRIM TRUE TRUNC UPPER
VALUE VLOOKUP WEEKDAY WEEKNUM YEAR
""".split()
)
REFERENCE = re.compile(
    r"(?:(?:'[^']+'|[\w.]+)!)?\$?[A-Za-z]{1,3}\$?[1-9][0-9]*"
    r"(?::\$?[A-Za-z]{1,3}\$?[1-9][0-9]*)?"
)


def _validate_formula(formula):
    if (
        not isinstance(formula, str)
        or not formula.startswith("=")
        or not formula[1:].strip()
    ):
        raise ValueError("formula 必须是以等号开头的 Excel 公式")
    if len(formula) > 8192 or any(x in formula for x in ("|", "[", "]", "://", "\\")):
        raise ValueError("公式过长或包含外部引用")
    for token in Tokenizer(formula).items:
        if token.type == "FUNC" and token.subtype == "OPEN":
            if token.value[:-1].upper() not in FUNCTIONS:
                raise ValueError("公式使用了未开放的函数")
        if token.subtype == "RANGE" and not REFERENCE.fullmatch(token.value):
            raise ValueError("公式只能引用本工作簿的 A1 单元格或矩形区域")


def _preview(book, limit):
    """按表分配可见内容的字符预算，超长表保留首尾行及实际行列号。"""
    result = []
    for sheet in book:
        rows = []
        for cells in sheet.iter_rows():
            values = {
                c.coordinate: str(c.value)[:500] for c in cells if c.value is not None
            }
            if values:
                rows.append(values)
        budget = limit // len(book.sheetnames)
        visible = []
        for i in range(len(rows)):
            row = rows[i // 2] if i % 2 == 0 else rows[-(i // 2) - 1]
            budget -= len(json.dumps(row, ensure_ascii=False))
            if budget < 0:
                break
            visible.append(row)
        result.append(
            {
                "sheet": sheet.title,
                "dimension": sheet.calculate_dimension(),
                "merged_ranges": [str(area) for area in sheet.merged_cells.ranges],
                "rows": visible[::2] + visible[1::2][::-1],
                "truncated": len(visible) < len(rows),
            }
        )
    return result


def _write(sheet, address, value):
    if value is not None and type(value) not in (str, int, float, bool):
        raise ValueError("单元格值类型错误")
    if isinstance(value, str) and (value.startswith("=") or len(value) > 32767):
        raise ValueError("公式请使用 formula 字段，文本长度上限为 32767")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("数值必须有限")
    sheet[address] = value


def apply_edits(book, allowed: list[Target], content: str):
    parsed = json.loads(content)
    edits = parsed.get("edits") if isinstance(parsed, dict) else None
    if not isinstance(edits, list) or not edits:
        raise ValueError("需要非空 edits 数组")
    for edit in edits:
        if not isinstance(edit, dict) or "range" not in edit or "sheet" not in edit:
            raise ValueError("每项操作必须提供 sheet 和 range")
        mode = set(edit) - {"range", "sheet"}
        if mode not in ({"value"}, {"values"}, {"formula"}):
            raise ValueError("每项操作只能指定 value、values、formula 之一")
        sheet_name, area = edit["sheet"], edit["range"]
        if (
            not isinstance(sheet_name, str)
            or sheet_name not in book.sheetnames
            or not isinstance(area, str)
            or "!" in area
            or "," in area
        ):
            raise ValueError("工作表名和单个矩形区域须分开指定")
        (target,) = targets(
            {"answer_sheet": sheet_name, "answer_position": area}, book.sheetnames
        )
        left, top, right, bottom = target.bounds
        if not any(
            x.sheet == target.sheet
            and x.bounds[0] <= left
            and x.bounds[1] <= top
            and right <= x.bounds[2]
            and bottom <= x.bounds[3]
            for x in allowed
        ):
            raise ValueError("写入位置超出题目目标区域")
        sheet = book[target.sheet]
        # 如 J23:N23 是同一个合并单元格，整块填充只操作左上角。
        addresses = [
            addr for addr in target.cells() if not isinstance(sheet[addr], MergedCell)
        ]
        if not addresses:
            raise ValueError("目标只含合并单元格的非首格")
        if "formula" in edit:
            _validate_formula(edit["formula"])
            origin = f"{get_column_letter(left)}{top}"
            translator = Translator(edit["formula"], origin=origin)
            for address in addresses:
                sheet[address] = translator.translate_formula(address)
        elif "values" in edit:
            rows = edit["values"]
            if (
                not isinstance(rows, list)
                or len(rows) != bottom - top + 1
                or any(
                    not isinstance(row, list) or len(row) != right - left + 1
                    for row in rows
                )
            ):
                raise ValueError("values 矩阵大小与区域不符")
            for address, value in zip(
                target.cells(), (v for row in rows for v in row), strict=True
            ):
                if isinstance(sheet[address], MergedCell) and value is None:
                    continue
                _write(sheet, address, value)
        else:
            for address in addresses:
                _write(sheet, address, edit["value"])


def recalculate(book, output: Path, deadline: float):
    """每次重算使用独立工作目录，避免并发共享配置或触发 Windows 长路径限制。"""
    exe = shutil.which("soffice.com" if os.name == "nt" else "soffice") or shutil.which(
        "soffice"
    )
    if not exe:
        raise RuntimeError("公式重算需要 LibreOffice，未找到 soffice")
    parent = output.parent
    if os.name == "nt" and len(str(parent.resolve())) > 110:
        parent = Path(__file__).resolve().parents[3]
    with TemporaryDirectory(dir=parent, prefix=".calc-") as folder:
        root = Path(folder).resolve()
        source = root / "book.xlsx"
        converted = root / "result"
        converted.mkdir()
        book.save(source)
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("公式重算超时")
        command = [
            exe,
            "-env:UserInstallation=" + (root / "profile").as_uri(),
            "--headless",
            "--norestore",
            "--convert-to",
            "xlsx",
            "--outdir",
            str(converted),
            str(source),
        ]
        process = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=seconds,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        computed = converted / source.name
        if process.returncode or not computed.is_file():
            raise RuntimeError("LibreOffice 公式重算失败")
        shutil.copyfile(computed, output)


class SpreadsheetSolver:
    def __init__(self, model, grader, max_tokens, preview_chars, calc_timeout):
        self.model = model
        self.grader = grader
        self.max_tokens = max_tokens
        self.preview_chars = preview_chars
        self.calc_timeout = calc_timeout

    def __call__(self, client, question, root, remaining):
        deadline = time.monotonic() + remaining
        qid = question["question_id"]
        path = (root / question["init_xlsx"]).resolve()
        if not path.is_relative_to(root.resolve()) or path.name != "init.xlsx":
            raise ValueError("只允许使用题库目录内的 init.xlsx")
        self.grader.check_question(question)
        book = load_workbook(path, keep_links=False)
        result = QuestionResult(qid)
        try:
            # 有些题要求把结果写到新表。只接受题面指定的目标表，不由模型任意建表。
            names = book.sheetnames
            known = {name.casefold() for name in names}
            for raw in question.get("answer_sheet", "").split(","):
                name = raw.strip(" '")
                if name and name.casefold() not in known:
                    names.append(name)
                    known.add(name.casefold())
            allowed = targets(question, names)
            for target in allowed:
                if target.sheet not in book.sheetnames:
                    book.create_sheet(target.sheet)
            data = {
                "skill": client.client_skill.read_text(encoding="utf-8"),
                "instruction": question["instruction"],
                "targets": [{"sheet": x.sheet, "range": x.area} for x in allowed],
                "workbook": _preview(book, self.preview_chars),
                "allowed_functions": sorted(FUNCTIONS),
            }
            messages = [
                {
                    "role": "system",
                    "content": client.work_prompt.read_text(encoding="utf-8"),
                },
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ]
            reply = self.model.chat(
                client, messages, self.max_tokens, deadline - time.monotonic()
            )
            result.trajectory = reply.content
            result.token_usage = reply.token_usage
            try:
                apply_edits(book, allowed, reply.content)
            except (
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                IndexError,
                TokenizerError,
                TranslatorError,
                IllegalCharacterError,
            ) as exc:
                result.execution_error = f"操作无效：{exc}"
                return result
            output = client.question_record / qid / "output.xlsx"
            output.parent.mkdir(exist_ok=True)  # 重算或判分失败后可重试同一题。
            if any(
                book[x.sheet][address].data_type == "f"
                for x in allowed
                for address in x.cells()
            ):
                recalculate(
                    book, output, min(deadline, time.monotonic() + self.calc_timeout)
                )
            else:
                book.save(output)
            try:
                result.is_correct, result.feedback = self.grader.grade(question, output)
            except Exception as exc:
                # 读取标准工作簿失败时，异常原文可能含答案单元格的内容。
                result.grader_error = f"判分失败：{type(exc).__name__}"
        except Exception as exc:
            if not result.trajectory:
                raise
            result.grader_error = f"工作簿处理失败：{type(exc).__name__} {exc}"
        finally:
            book.close()
        return result
