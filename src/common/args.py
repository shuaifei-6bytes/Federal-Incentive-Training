"""联邦 Skill 训练的核心超参数。"""

import argparse


def build_parser():
    parser = argparse.ArgumentParser(description="联邦 Skill 训练超参数")
    parser.add_argument(
        "--M",
        dest="m",
        type=int,
        default=10,
        help="客户端数量，默认 10",
    )
    parser.add_argument(
        "--N",
        dest="n",
        type=int,
        default=3,
        help="每轮中标客户端数量，默认 3",
    )
    parser.add_argument(
        "--delta_d",
        type=int,
        default=1,
        help="调整题量时移动的档位数，默认 1",
    )
    parser.add_argument(
        "--H",
        dest="h",
        type=int,
        default=5,
        help="每个训练段包含的轮数，默认 5",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.2,
        help="任务执行能力权重，默认 0.2，反思能力权重为 1 减该值",
    )
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    for name in ["m", "n", "delta_d", "h"]:
        if getattr(args, name) < 1:
            parser.error(f"{name} 必须大于 0")
    if args.n > args.m:
        parser.error("N 不能超过 M")
    if not 0 <= args.alpha <= 1:
        parser.error("alpha 必须在 0 到 1 之间")
    return args


if __name__ == "__main__":
    print(parse_args())
