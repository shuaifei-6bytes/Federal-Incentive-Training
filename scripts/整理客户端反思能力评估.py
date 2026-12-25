"""把客户端反思能力评估表格整理成统一目录中的四种格式。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
来源 = ROOT / "experiment/客户端反思能力评估/准确率汇总.md"
输出目录 = ROOT / "experiment/客户端反思能力评估"
表格规格 = 输出目录 / "准确率汇总_表格规格.json"
前缀 = "准确率汇总"


def 写json(path: Path, data) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def 读取表格() -> tuple[list[str], list[list[str]]]:
    行 = []
    for 文本 in 来源.read_text(encoding="utf-8").splitlines():
        if not 文本.startswith("|"):
            continue
        内容 = [item.strip() for item in 文本.strip().strip("|").split("|")]
        if all(set(item) <= {"-", ":"} for item in 内容):
            continue
        行.append(内容)
    if len(行) < 2:
        raise ValueError("来源表格没有数据")
    表头 = 行[0]
    数据 = 行[1:]
    if 表头 == ["组别", "答对题数", "总题数", "准确率", "较无技能变化"]:
        return 表头, 数据
    if 表头 == ["组别", "客户端模型", "答对题数", "总题数", "准确率", "较无技能变化"]:
        return 表头, 数据
    raise ValueError("来源表头与预期不一致")


def main() -> None:
    表头, 数据 = 读取表格()
    输出目录.mkdir(parents=True, exist_ok=True)
    客户端配置 = yaml.safe_load(
        (ROOT / "configs/clients/client_config.yaml").read_text(encoding="utf-8")
    )["clients"]
    输出表头 = ["组别", "客户端模型", "答对题数", "总题数", "准确率", "较无技能变化"]
    结构化 = []
    for row in 数据:
        if len(row) == 5:
            组别, 答对, 总题数, 准确率, 变化 = row
            模型 = "step-5" if 组别 == "无技能" else 客户端配置[组别]["model"]
        elif len(row) == 6:
            组别, 模型, 答对, 总题数, 准确率, 变化 = row
        else:
            raise ValueError("表格列数不一致")
        结构化.append(
            {
                "组别": 组别,
                "客户端模型": 模型,
                "答对题数": int(答对),
                "总题数": int(总题数),
                "准确率": float(准确率.rstrip("%")) / 100,
                "较无技能变化": 变化,
            }
        )
    写json(
        输出目录 / f"{前缀}.json",
        {
            "来源": str(来源.relative_to(ROOT)),
            "统计口径": "原始一百道验证题 无技能与十份Skill均由step-5作答",
            "表头": 输出表头,
            "数据": 结构化,
        },
    )
    with (输出目录 / f"{前缀}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(输出表头)
        for item in 结构化:
            writer.writerow(
                [
                    item["组别"],
                    item["客户端模型"],
                    item["答对题数"],
                    item["总题数"],
                    f"{item['准确率']:.2%}",
                    item["较无技能变化"],
                ]
            )
    文本 = [
        "# 客户端反思能力评估",
        "",
        "统计口径：原始 100 道验证题。无技能与十份 Skill 均由 step-5 作答。",
        "",
        "| " + " | ".join(输出表头) + " |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in 结构化:
        文本.append(
            "| "
            + " | ".join(
                [
                    item["组别"],
                    item["客户端模型"],
                    str(item["答对题数"]),
                    str(item["总题数"]),
                    f"{item['准确率']:.2%}",
                    item["较无技能变化"],
                ]
            )
            + " |"
        )
    (输出目录 / f"{前缀}.md").write_text("\n".join(文本) + "\n", encoding="utf-8")

    样式表头 = [{"value": value, "bold": True, "fill": "DDEBF7", "border": "thin"} for value in 输出表头]
    表格行 = [
        [
            item["组别"],
            item["客户端模型"],
            item["答对题数"],
            item["总题数"],
            {"value": item["准确率"], "format": "0.00%"},
            item["较无技能变化"],
        ]
        for item in 结构化
    ]
    规格 = {
        "sheets": [
            {
                "name": "准确率汇总",
                "rows": [样式表头, *表格行],
                "column_widths": {"A": 18, "B": 30, "C": 12, "D": 12, "E": 12, "F": 20},
                "freeze_panes": "A2",
                "autofilter": f"A1:F{len(表格行) + 1}",
            },
            {
                "name": "说明",
                "rows": [
                    ["项目", "说明"],
                    ["来源", str(来源.relative_to(ROOT))],
                    ["统计口径", "原始一百道验证题"],
                    ["评测模型", "step-5"],
                    ["组别", "无技能基准和十份客户端Skill"],
                ],
                "column_widths": {"A": 18, "B": 80},
            },
        ]
    }
    写json(表格规格, 规格)
    print(json.dumps({"输出目录": str(输出目录), "数据行": len(结构化)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
