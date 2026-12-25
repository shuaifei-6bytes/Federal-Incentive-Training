"""在买方验证集上评估同批客户端 Skill。默认离线，重复运行自动续评。"""

import argparse
from pathlib import Path

import yaml

from .runner import ROOT, run_assessment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/assessment.yaml")
    parser.add_argument(
        "--skills-dir", required=True, type=Path, help="一批客户端 Skill 的实验目录"
    )
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument(
        "--live", action="store_true", help="显式开启真实服务器模型调用，可能产生费用"
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    print(
        "真实服务器评估" if args.live else "离线模拟，不加载密钥，不调用模型。",
        flush=True,
    )
    output = run_assessment(
        config, args.skills_dir, args.output_root.resolve(), live=args.live
    )
    print(f"评估结果 {output / 'scores.json'}")


if __name__ == "__main__":
    main()
