"""汇总能力解耦实验并绘制散点图。"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def 找最新实验目录(given: str | None) -> Path:
    if given:
        path = Path(given)
        return path if path.is_absolute() else ROOT / path
    root = ROOT / "records/能力解耦验证_100题表格任务"
    candidates = [p for p in root.iterdir() if p.is_dir() and not p.name.startswith("冒烟_")]
    if not candidates:
        raise ValueError("没有找到正式实验目录")
    return max(candidates, key=lambda p: p.name)


def 读取json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def 排名(values: list[float]) -> list[float]:
    """平均秩用于处理并列值。"""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2
        for k in order[i:j]:
            ranks[k] = rank
        i = j
    return ranks


def 相关系数(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("相关系数至少需要两个点")
    mx, my = statistics.mean(xs), statistics.mean(ys)
    numerator = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denominator = math.sqrt(
        sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)
    )
    return numerator / denominator if denominator else 0.0


def 斯皮尔曼(xs: list[float], ys: list[float]) -> float:
    return 相关系数(排名(xs), 排名(ys))


def 拟合直线(xs: list[float], ys: list[float]):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    denominator = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denominator if denominator else 0.0
    return slope, my - slope * mx


def 写svg(path: Path, rows: list[dict], rho: float, slope: float, intercept: float) -> None:
    width, height = 1000, 700
    left, right, top, bottom = 90, 950, 80, 610
    xs = [r["客户端无技能正确率"] for r in rows]
    ys = [r["技能增益百分点"] for r in rows]
    xmin, xmax = 0.0, 100.0
    ymin, ymax = min(ys), max(ys)
    pad = max(2.0, (ymax - ymin) * 0.15)
    ymin, ymax = ymin - pad, ymax + pad

    def sx(x):
        return left + (x - xmin) / (xmax - xmin) * (right - left)

    def sy(y):
        return bottom - (y - ymin) / (ymax - ymin) * (bottom - top)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:"SimHei","Microsoft YaHei","Noto Sans CJK SC",sans-serif;fill:#222}</style>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#333" stroke-width="1.5"/>',
    ]
    for x in range(0, 101, 20):
        px = sx(x)
        parts.append(f'<line x1="{px}" y1="{bottom}" x2="{px}" y2="{bottom+6}" stroke="#333"/>')
        parts.append(f'<text x="{px}" y="{bottom+25}" text-anchor="middle" font-size="14">{x}</text>')
    for i in range(5):
        y = ymin + (ymax - ymin) * i / 4
        py = sy(y)
        parts.append(f'<line x1="{left-6}" y1="{py}" x2="{left}" y2="{py}" stroke="#333"/>')
        parts.append(f'<text x="{left-12}" y="{py+5}" text-anchor="end" font-size="14">{y:.1f}</text>')
    zero_y = sy(0)
    parts.append(f'<line x1="{left}" y1="{zero_y}" x2="{right}" y2="{zero_y}" stroke="#999" stroke-dasharray="5 5"/>')
    x1, x2 = xmin, xmax
    y1, y2 = slope * x1 + intercept, slope * x2 + intercept
    parts.append(
        f'<line x1="{sx(x1)}" y1="{sy(y1)}" x2="{sx(x2)}" y2="{sy(y2)}" stroke="#d95f02" stroke-width="2.5"/>'
    )
    for index, row in enumerate(rows):
        px, py = sx(row["客户端无技能正确率"]), sy(row["技能增益百分点"])
        parts.append(f'<circle cx="{px}" cy="{py}" r="6" fill="#1b9e77" stroke="#fff" stroke-width="1.5"/>')
        dy = -12 if index % 2 == 0 else 20
        parts.append(
            f'<text x="{px+8}" y="{py+dy}" font-size="13">{html.escape(row["客户端模型"])}</text>'
        )
    parts.append(
        f'<text x="{width/2}" y="{height-45}" text-anchor="middle" font-size="18">客户端无 Skill 正确率（%）</text>'
    )
    parts.append(
        f'<text x="25" y="{height/2}" text-anchor="middle" font-size="18" transform="rotate(-90 25 {height/2})">step-5 技能增益（百分点）</text>'
    )
    parts.append(
        f'<text x="{right}" y="{top-20}" text-anchor="end" font-size="18">Spearman ρ = {rho:.3f}</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def 尝试画png(path: Path, rows: list[dict], rho: float, slope: float, intercept: float) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    xs = [r["客户端无技能正确率"] for r in rows]
    ys = [r["技能增益百分点"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=200)
    ax.axhline(0, color="#888", linestyle="--", linewidth=1)
    ax.plot([0, 100], [intercept, slope * 100 + intercept], color="#d95f02", linewidth=2, label="趋势线")
    ax.scatter(xs, ys, s=55, color="#1b9e77", edgecolors="white", linewidths=0.8, zorder=3)
    for x, y, row in zip(xs, ys, rows):
        ax.annotate(row["客户端模型"], (x, y), xytext=(6, 6), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("客户端无 Skill 正确率（%）")
    ax.set_ylabel("step-5 技能增益（百分点）")
    ax.set_title(f"模型执行能力与反思总结能力（Spearman ρ = {rho:.3f}）")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--实验目录")
    args = parser.parse_args()
    experiment = 找最新实验目录(args.实验目录)

    client_root = experiment / "01_客户端无技能测评"
    client_summaries = {}
    for path in client_root.glob("*/summary.json"):
        data = 读取json(path)
        if data.get("status") == "completed":
            client_summaries[data["client_id"]] = data
    score_paths = list((experiment / "03_服务器技能测评").rglob("scores.json"))
    if not score_paths:
        raise ValueError("没有找到服务器测评 scores.json")
    scores = 读取json(score_paths[0])
    if scores.get("status") != "completed" or scores.get("simulation") is not False:
        raise ValueError("服务器测评不是已完成正式结果")
    token_path = score_paths[0].with_name("token_usage.json")
    server_usage = 读取json(token_path) if token_path.is_file() else {"groups": {}}
    if set(client_summaries) != set(scores["clients"]):
        raise ValueError("客户端无技能测评与服务器测评的客户端名单不一致")

    rows = []
    for cid in sorted(client_summaries):
        client = client_summaries[cid]
        server = scores["clients"][cid]
        rows.append(
            {
                "客户端": cid,
                "客户端模型": client["model"],
                "客户端无技能正确率": client["accuracy"],
                "服务器基准正确率": scores["baseline_accuracy"],
                "服务器加载技能正确率": server["accuracy"],
                "技能增益百分点": (server["accuracy"] - scores["baseline_accuracy"]) * 100,
                "客户端无技能token": client["token_usage"]["effective_total_tokens"],
                "服务器加载技能token": server_usage.get("groups", {})
                .get(cid, {})
                .get("effective_total_tokens", ""),
            }
        )
    xs = [r["客户端无技能正确率"] * 100 for r in rows]
    ys = [r["技能增益百分点"] for r in rows]
    rho = 斯皮尔曼(xs, ys)
    slope, intercept = 拟合直线(xs, ys)

    output = experiment / "汇总结果"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "汇总结果.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    写json(
        output / "汇总结果.json",
        {
            "实验目录": str(experiment),
            "服务器模型": scores["model"],
            "服务器基准正确率": scores["baseline_accuracy"],
            "Spearman_rho": rho,
            "趋势线斜率": slope,
            "趋势线截距": intercept,
            "客户端": rows,
        },
    )
    svg = output / "能力解耦散点图.svg"
    写svg(svg, rows, rho, slope, intercept)
    png = output / "能力解耦散点图.png"
    if not 尝试画png(png, rows, rho, slope, intercept):
        print("未安装 matplotlib，已生成 SVG；可用 Windows Python 补生成 PNG")
    print(f"汇总结果：{output}")
    print(f"Spearman ρ = {rho:.3f}")


def 写json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
