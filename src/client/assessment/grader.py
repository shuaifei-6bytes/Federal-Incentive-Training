"""按题号独立判分。标准工作簿和标准值只在本模块读取。"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, time
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from openpyxl import load_workbook
from openpyxl.cell.cell import ERROR_CODES
from openpyxl.utils import get_column_letter, range_boundaries
from openpyxl.utils.cell import coordinate_from_string, quote_sheetname
from openpyxl.utils.datetime import to_excel


@cache
def _legacy_excel(archive):
    # 只在复现旧 Excel 评估时解到进程临时目录，不重新铺开项目题库。
    temp = TemporaryDirectory(prefix="excel-")
    with ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith(("dataset/buyer/reflection/", "dataset/buyer/validation/")):
                z.extract(name, temp.name)
    return temp


def excel_path(path: Path) -> Path:
    root = Path(__file__).resolve().parents[3]
    if path.exists() or not any(path.is_relative_to(root / "dataset/buyer" / d)
                                for d in ("reflection", "validation")):
        return path
    archive = root / "records/能力解耦验证_100题表格任务/原Excel划分.zip"
    return Path(_legacy_excel(archive).name) / path.relative_to(root)


@dataclass(frozen=True)
class Target:
    sheet: str
    area: str
    bounds: tuple[int, int, int, int]

    def cells(self):
        left, top, right, bottom = self.bounds
        for row in range(top, bottom + 1):
            for col in range(left, right + 1):
                yield f"{get_column_letter(col)}{row}"


def targets(question: dict, sheetnames: list[str]) -> list[Target]:
    """兼容无表名、引号不成对、引号包裹感叹号及多表区域。"""
    sheets = {s.casefold(): s for s in sheetnames}
    defaults = [s.strip(" '") for s in question.get("answer_sheet", "").split(",")]
    result = []
    for index, item in enumerate(question["answer_position"].split(",")):
        raw_sheet, _, area = item.strip().rpartition("!")
        name = raw_sheet.strip(" '") or defaults[min(index, len(defaults) - 1)]
        sheet = sheets[(name or sheetnames[0]).casefold()]
        area = area.strip(" '").replace("$", "").upper()
        bounds = range_boundaries(area)
        left, top, right, bottom = bounds
        if None in bounds or not (
            1 <= left <= right <= 16384 and 1 <= top <= bottom <= 1048576
        ):
            raise ValueError("无效的判分区域")
        result.append(Target(sheet, area, bounds))
    return result


def _value(value, epoch):
    if value is None:
        return ""
    if isinstance(value, (date, time)):
        value = to_excel(value, epoch)
    if isinstance(value, str):
        value = value.strip()
        try:
            value = float(value.replace(",", ""))
        except ValueError:
            return value
    return round(float(value), 4) if isinstance(value, (float, int)) else value


def _mismatch_kind(cell, observed, wanted):
    """只描述可观察到的错误，不输出标准值、差值或推测的成因。"""
    if cell.data_type == "e":
        code = f" {cell.value}" if cell.value in ERROR_CODES else ""
        return "公式计算错误" + code
    if observed == "":
        return "预测结果为空"
    if type(observed) is not type(wanted):
        return "数据类型不匹配"
    if isinstance(cell.value, (date, time)):
        return "日期或时间不匹配"
    if isinstance(observed, float):
        return "数值不匹配"
    if isinstance(observed, str):
        return "文本不匹配"
    return "内容不匹配"


def _error_ranges(addresses):
    """同列、同类型的相邻错格可以合并，不能跨过正确单元格。"""
    columns = defaultdict(set)
    for address in addresses:
        col, row = coordinate_from_string(address)
        columns[col].add(row)
    for col, rows in columns.items():
        ordered = iter(sorted(rows))
        start = end = next(ordered)
        for row in ordered:
            if row != end + 1:
                yield f"{col}{start}" if start == end else f"{col}{start}:{col}{end}"
                start = row
            end = row
        yield f"{col}{start}" if start == end else f"{col}{start}:{col}{end}"


class SpreadsheetGrader:
    def __init__(self, answer_file: Path, *, cell_feedback: bool = False):
        self.cell_feedback = cell_feedback
        self.root = answer_file.parent.resolve()
        self.answers = {}
        with answer_file.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = row["question_id"]
                path = (self.root / row["golden_xlsx"]).resolve()
                if qid in self.answers or not path.is_relative_to(self.root):
                    raise ValueError("判分题号重复或答案路径越界")
                if path.name != "golden.xlsx" or not path.is_file():
                    raise ValueError(f"{qid} 缺少标准工作簿")
                self.answers[qid] = (row, path)

    def check_question(self, question):
        entry = self.answers.get(question["question_id"])
        keys = ("id", "instruction", "answer_position", "answer_sheet", "init_xlsx")
        if not entry or any(entry[0][k] != question[k] for k in keys):
            raise ValueError("作答题与判分题不匹配")

    def grade(self, question: dict, output: Path) -> tuple[bool, str]:
        self.check_question(question)
        row, reference = self.answers[question["question_id"]]
        gold = load_workbook(reference, data_only=True, keep_links=False)
        try:
            predicted = load_workbook(output, data_only=True, keep_links=False)
            try:
                count = wrong = 0
                errors = defaultdict(list)
                missing = []
                for target in targets(row, gold.sheetnames):
                    expected = gold[target.sheet]
                    if target.sheet not in predicted.sheetnames:
                        if not self.cell_feedback:
                            return False, "缺少目标工作表"
                        missing.append(
                            f"{quote_sheetname(target.sheet)}!{target.area}：缺少目标工作表"
                        )
                        left, top, right, bottom = target.bounds
                        size = (right - left + 1) * (bottom - top + 1)
                        count += size
                        wrong += size
                        continue
                    actual = predicted[target.sheet]
                    for address in target.cells():
                        count += 1
                        a, b = actual[address], expected[address]
                        observed = _value(a.value, predicted.epoch)
                        wanted = _value(b.value, gold.epoch)
                        if a.data_type == "e" or observed != wanted:
                            wrong += 1
                            if self.cell_feedback:
                                kind = _mismatch_kind(a, observed, wanted)
                                errors[target.sheet, kind].append(address)
                lines = [f"目标区域共 {count} 格，{wrong} 格不符", *missing]
                for (sheet, kind), addresses in errors.items():
                    locations = "、".join(
                        f"{quote_sheetname(sheet)}!{area}"
                        for area in _error_ranges(addresses)
                    )
                    lines.append(f"{locations}：{kind}")
                return wrong == 0, "\n".join(lines)
            finally:
                predicted.close()
        finally:
            gold.close()
