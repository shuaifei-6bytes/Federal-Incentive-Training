"""把十个客户端的无技能一百题测评汇总到统一目录。"""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
旧九端 = ROOT / "其它/归档record/能力解耦验证/20261217_192749_042884/01_客户端无技能测评"
第四端补跑 = ROOT / "records/能力解耦验证_100题表格任务/第四客户端无技能补跑_20261219_114616_366733/01_客户端无技能测评"
六题补测 = ROOT / "records/能力解耦验证_100题表格任务/第四客户端超时六题补测_20261219_132327_258986"
输出根 = ROOT / "records/十客户端无技能表格测试_100题"
表格目录 = ROOT / "experiment/十客户端执行能力测试"
表格规格 = 表格目录 / "准确率汇总_表格规格.json"
补测题号 = [
    "buyer_validation_0001",
    "buyer_validation_0004",
    "buyer_validation_0042",
    "buyer_validation_0055",
    "buyer_validation_0082",
    "buyer_validation_0090",
]


def 读json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def 写json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def 复制树(来源: Path, 目标: Path) -> None:
    shutil.copytree(来源, 目标, dirs_exist_ok=True, copy_function=shutil.copy2)


def 读取逐题记录(目录: Path) -> dict:
    return {
        path.stem: 读json(path)
        for path in 目录.glob("buyer_validation_*.json")
    }


def 汇总逐题(客户端: str, 模型: str, 记录: dict, 额外耗时: float = 0) -> dict:
    未完成 = sorted(题号 for 题号, row in 记录.items() if row.get("status") != "completed")
    正确 = sum(row.get("is_correct") is True for row in 记录.values())
    用量 = {
        key: sum(int(row.get("token_usage", {}).get(key, 0)) for row in 记录.values())
        for key in ("input_tokens", "cached_input_tokens", "output_tokens", "call_count")
    }
    异常 = [
        {
            "question_id": 题号,
            "异常类型": row.get("异常类型", "unknown"),
            "error": row.get("error", ""),
            "attempts": row.get("attempts", 0),
            "token_usage": row.get("token_usage", {}),
        }
        for 题号, row in sorted(记录.items())
        if row.get("status") != "completed"
    ]
    return {
        "client_id": 客户端,
        "model": 模型,
        "status": "incomplete" if 未完成 else "completed",
        "completed_questions": len(记录) - len(未完成),
        "total_questions": len(记录),
        "correct_questions": 正确,
        "accuracy": 正确 / len(记录),
        "failed_questions": 未完成,
        "anomalies": 异常,
        "elapsed_seconds": 额外耗时,
        "token_usage": 用量,
    }


def 合并第四端(目标: Path, 模型: str) -> dict:
    复制树(第四端补跑 / "client_4", 目标)
    for 题号 in 补测题号:
        来源 = 六题补测 / "client_4" / f"{题号}.json"
        目标文件 = 目标 / f"{题号}.json"
        shutil.copy2(来源, 目标文件)
        来源输出 = 六题补测 / "client_4" / 题号
        if 来源输出.is_dir():
            复制树(来源输出, 目标 / 题号)
    for 名称 in ("复跑来源.json",):
        来源 = 第四端补跑.parent / 名称
        if 来源.is_file():
            shutil.copy2(来源, 目标 / 名称)
    shutil.copy2(六题补测 / "补测来源.json", 目标 / "六题补测来源.json")
    记录 = 读取逐题记录(目标)
    if len(记录) != 100:
        raise ValueError("第四客户端合并后不是一百题")
    原汇总 = 读json(第四端补跑 / "client_4/summary.json")
    补测汇总 = 读json(六题补测 / "client_4/summary.json")
    汇总 = 汇总逐题("client_4", 模型, 记录, 原汇总["elapsed_seconds"] + 补测汇总["elapsed_seconds"])
    汇总["说明"] = "原补跑记录加六题补测记录 合并后未修改原批"
    写json(目标 / "summary.json", 汇总)
    if 汇总["anomalies"]:
        写json(目标 / "异常题目.json", 汇总["anomalies"])
    清单 = 读json(第四端补跑 / "run.json")
    清单["retry_policy"]["time_budget_seconds_per_question"] = 180
    清单["retry_policy"]["note"] = "实际包装器使用默认180秒 原共享清单360秒为误写"
    清单["merged_supplement"] = {
        "source": str(六题补测.relative_to(ROOT)),
        "question_ids": 补测题号,
    }
    写json(目标 / "run.json", 清单)
    return 汇总


def 生成表格(汇总: list[dict]) -> None:
    表头 = ["客户端", "模型", "完成题数", "答对题数", "准确率", "失败题数", "失败题号", "状态"]
    行 = []
    for item in 汇总:
        行.append(
            [
                item["client_id"],
                item["model"],
                item["completed_questions"],
                item["correct_questions"],
                item["accuracy"],
                item["total_questions"] - item["completed_questions"],
                "、".join(item["failed_questions"]) or "无",
                "完成" if item["status"] == "completed" else "未完成",
            ]
        )
    写json(表格目录 / "准确率汇总.json", {"统计口径": "原始一百题 失败题不计分", "表头": 表头, "数据": 行})
    with (表格目录 / "准确率汇总.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(表头)
        writer.writerows(行)
    文本 = [
        "# 十客户端执行能力测试",
        "",
        "统计口径：每个客户端作答同一套一百道无技能验证题，失败题不计分。",
        "",
        "| " + " | ".join(表头) + " |",
        "|---|" + "---:|" * 7,
    ]
    for row in 行:
        展示 = list(row)
        展示[4] = f"{row[4]:.2%}"
        文本.append("| " + " | ".join(map(str, 展示)) + " |")
    文本.extend(
        [
            "",
            "说明：client_4 已合并六题补测结果；client_5 和 client_7 各有一题未完成。",
            "client_4 与旧九端题库完全一致。服务器最终一百题仅第四题与旧九端不同。",
            "当前提示词与旧服务器提示词不同，旧九端未保存提示词哈希，因此不能宣称所有外部条件完全一致。",
        ]
    )
    (表格目录 / "准确率汇总.md").write_text("\n".join(文本) + "\n", encoding="utf-8")

    样式表头 = [{"value": value, "bold": True, "fill": "DDEBF7", "border": "thin"} for value in 表头]
    表格行 = []
    for row in 行:
        表格行.append(
            [
                row[0],
                row[1],
                row[2],
                row[3],
                {"value": row[4], "format": "0.00%"},
                row[5],
                row[6],
                row[7],
            ]
        )
    规格 = {
        "sheets": [
            {
                "name": "准确率汇总",
                "rows": [样式表头, *表格行],
                "column_widths": {"A": 14, "B": 30, "C": 12, "D": 12, "E": 12, "F": 12, "G": 55, "H": 12},
                "freeze_panes": "A2",
                "autofilter": "A1:H11",
            },
            {
                "name": "说明",
                "rows": [
                    ["项目", "说明"],
                    ["统计口径", "每个客户端一百道无技能验证题 失败题不计分"],
                    ["client_4", "合并原补跑与六题补测 完成97题 答对12题"],
                    ["client_5", "完成99题 一道未完成"],
                    ["client_7", "完成99题 一道未完成"],
                    ["题库", "与旧九端完全一致 服务器最终题仅第四题不同"],
                    ["提示词", "当前提示词与旧服务器不同 旧九端未保存提示词哈希"],
                    ["原始产物", "records/十客户端无技能表格测试_100题"],
                ],
                "column_widths": {"A": 18, "B": 100},
            },
        ]
    }
    写json(表格规格, 规格)


def main() -> None:
    if 输出根.exists() and any(输出根.iterdir()):
        raise ValueError(f"输出目录不为空 {输出根}")
    if 表格目录.exists() and any(表格目录.iterdir()):
        raise ValueError(f"表格目录不为空 {表格目录}")
    输出根.mkdir(parents=True, exist_ok=True)
    表格目录.mkdir(parents=True, exist_ok=True)
    原清单 = 读json(旧九端 / "run.json")
    shutil.copy2(旧九端 / "run.json", 输出根 / "九端原始run.json")
    复制树(第四端补跑.parent / "题库", 输出根 / "题库")

    全部汇总 = []
    来源 = {}
    for index in range(1, 11):
        客户端 = f"client_{index}"
        模型 = 原清单["clients"][客户端]["model"]
        if index == 4:
            汇总 = 合并第四端(输出根 / 客户端, 模型)
            来源[客户端] = {
                "base": str(第四端补跑.relative_to(ROOT)),
                "supplement": str(六题补测.relative_to(ROOT)),
                "mode": "合并六题补测",
            }
        else:
            复制树(旧九端 / 客户端, 输出根 / 客户端)
            记录 = 读取逐题记录(输出根 / 客户端)
            if len(记录) != 100:
                raise ValueError(f"{客户端} 不是一百题")
            原汇总 = 读json(旧九端 / 客户端 / "summary.json")
            汇总 = 汇总逐题(客户端, 模型, 记录, 原汇总.get("elapsed_seconds", 0))
            写json(输出根 / 客户端 / "summary.json", 汇总)
            来源[客户端] = {"base": str(旧九端.relative_to(ROOT)), "mode": "原批复制"}
        全部汇总.append(汇总)

    写json(输出根 / "汇总.json", {"客户端": 全部汇总})
    写json(
        输出根 / "来源说明.json",
        {
            "生成时间": datetime.now().isoformat(timespec="seconds"),
            "题库": str((输出根 / "题库").relative_to(ROOT)),
            "客户端来源": 来源,
            "说明": "原批产物均保留 本目录只做复制和client_4合并",
        },
    )
    生成表格(全部汇总)
    print(json.dumps({"数据目录": str(输出根), "表格目录": str(表格目录), "客户端数": len(全部汇总)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
