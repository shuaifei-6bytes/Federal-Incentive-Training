"""把有错题依据的单条修订应用到上一版，未涉及的规则保留原文和顺序。"""

import json
import re


MAX_EDITS = 5
MAX_RULES = 10
TITLE = "# Excel 解题规则"


def read_array(content, key):
    data = json.loads(content)
    if (
        not isinstance(data, dict)
        or set(data) != {key}
        or not isinstance(data[key], list)
    ):
        raise ValueError(f"应只返回含 {key} 数组的 JSON 对象")
    return data[key]


def parse_edits(content, questions):
    edits = read_array(content, "edits")
    if len(edits) > MAX_EDITS:
        raise ValueError(f"增删改合计不得超过 {MAX_EDITS} 处")
    eligible = {q["number"] for q in questions if q["can_revise"]}
    for edit in edits:
        if not isinstance(edit, dict) or edit.get("op") not in (
            "add",
            "replace",
            "delete",
        ):
            raise ValueError("修订操作必须是 add、replace 或 delete")
        fields = {"op", "question", "reason"}
        if edit["op"] != "add":
            fields.add("target")
        if edit["op"] != "delete":
            fields.add("text")
        if set(edit) != fields:
            raise ValueError("修订字段与操作不匹配")
        if type(edit["question"]) is not int or edit["question"] not in eligible:
            raise ValueError("每处修订必须引用本批有可用错误提示的错题")
        if not isinstance(edit["reason"], str) or not edit["reason"].strip():
            raise ValueError("每处修订都需说明错误提示与修复依据")
    return edits


def apply_edits(previous, edits):
    if not edits:
        return previous
    lines = previous.splitlines()
    if lines and lines[0] != TITLE:
        raise ValueError("上一版 Skill 标题不符合约定")
    rules = []
    for line in lines[1:]:
        if not line.strip():
            continue
        prefix = f"{len(rules) + 1}. "
        if not line.startswith(prefix) or not line[len(prefix) :].strip():
            raise ValueError("上一版 Skill 必须按顺序逐行编号")
        rules.append(line[len(prefix) :])

    # 同批删除不会移动后续操作的目标，新增规则不能在同一批再改。
    touched = set()
    additions = []
    for edit in edits:
        op = edit["op"]
        if op != "delete":
            text = edit["text"]
            if (
                not isinstance(text, str)
                or not text.strip()
                or len(text.splitlines()) != 1
                or re.match(r"^\s*(?:#|[-*+]\s|\d+(?:[、)]|\.(?!\d)))", text)
            ):
                raise ValueError("一处修订只能包含一条非空、无编号的单行规则")
            text = text.strip()
        if op == "add":
            additions.append(text)
            continue
        target = edit["target"]
        if (
            type(target) is not int
            or not 1 <= target <= len(rules)
            or target in touched
        ):
            raise ValueError("target 必须是上一版未重复使用的规则编号")
        touched.add(target)
        rules[target - 1] = None if op == "delete" else text

    merged = [rule for rule in rules if rule is not None] + additions
    if len(merged) > MAX_RULES or len(set(merged)) != len(merged):
        raise ValueError(f"合并后的规则不得重复或超过 {MAX_RULES} 条")
    if not merged:
        return ""
    return (
        TITLE + "\n\n" + "\n".join(f"{i}. {rule}" for i, rule in enumerate(merged, 1))
    )
