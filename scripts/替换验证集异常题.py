"""把验证集中输出过长的异常题替换为另一道电子表格题，并保留备份。"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from 准备买方反思数据 import clean, operation, sha256, stats, visible

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dataset" / "source" / "spreadsheetbench"
VALIDATION = ROOT / "dataset/buyer/validation"
REFLECTION = ROOT / "dataset/buyer/reflection"
OLD_ID = "146-49"
NEW_ID = "384-4"
QUESTION_ID = "buyer_validation_0004"


def 读jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def 写jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    source_rows = 读jsonl(SOURCE / "test.jsonl")
    new_row = next(row for row in source_rows if row["id"] == NEW_ID)
    full = 读jsonl(VALIDATION / "validation.jsonl")
    inputs = 读jsonl(VALIDATION / "inputs.jsonl")
    reflection = 读jsonl(REFLECTION / "train.jsonl")
    if any(row["id"] == NEW_ID for row in full + reflection):
        raise ValueError(f"替换题 {NEW_ID} 已存在于训练集或验证集")
    index = next(i for i, row in enumerate(full) if row["id"] == OLD_ID)
    if full[index]["question_id"] != QUESTION_ID or inputs[index]["question_id"] != QUESTION_ID:
        raise ValueError("异常题位置与预期不符")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = VALIDATION / f"备份_替换前_{stamp}"
    backup.mkdir(parents=True, exist_ok=False)
    for name in ("inputs.jsonl", "validation.jsonl", "manifest.json", "使用说明.md"):
        shutil.copy2(VALIDATION / name, backup / name)
    old_folder = VALIDATION / "spreadsheets" / OLD_ID
    if old_folder.exists():
        shutil.copytree(old_folder, backup / "spreadsheets" / OLD_ID)

    replacement_full = {"question_id": QUESTION_ID, **clean(new_row)}
    replacement_visible = visible(new_row, QUESTION_ID)
    full[index] = replacement_full
    inputs[index] = replacement_visible
    写jsonl(VALIDATION / "validation.jsonl", full)
    写jsonl(VALIDATION / "inputs.jsonl", inputs)

    target_folder = VALIDATION / "spreadsheets" / NEW_ID
    target_folder.mkdir(parents=True, exist_ok=True)
    for key in ("init_xlsx", "golden_xlsx"):
        shutil.copy2(SOURCE / new_row[key], target_folder / Path(new_row[key]).name)

    manifest_path = VALIDATION / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["validation_replacements"] = {
        **manifest.get("validation_replacements", {}),
        OLD_ID: NEW_ID,
    }
    manifest["validation"]["ids"] = [row["id"] for row in full]
    manifest["validation"].update(stats(full))
    files = manifest["validation"]["files"]
    for key in ("init_xlsx", "golden_xlsx"):
        files.pop(new_row[key], None)
        target = target_folder / Path(new_row[key]).name
        files[new_row[key]] = {"size": target.stat().st_size, "sha256": sha256(target)}
    manifest["validation"]["files"] = files
    manifest["replacement_note"] = (
        f"{QUESTION_ID} 原题 {OLD_ID} 输出过长，替换为同类型 {NEW_ID}，其余 99 题不变。"
    )
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    readme = VALIDATION / "使用说明.md"
    text = readme.read_text(encoding="utf-8")
    text += (
        f"\n## 异常题替换\n\n"
        f"第 4 题原来源题号 {OLD_ID} 需要输出过长，已替换为同类型题 {NEW_ID}。"
        f"替换仅影响 `buyer_validation_0004`，其余 99 题不变。备份位于 `{backup.name}`。\n"
    )
    readme.write_text(text, encoding="utf-8")
    print(f"已替换 {QUESTION_ID}: {OLD_ID} -> {NEW_ID}")
    print(f"备份目录：{backup}")


if __name__ == "__main__":
    main()
