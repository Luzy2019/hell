"""
Train and evaluate a simple MNIST classifier whose optimizer is implemented
from scratch in Julia.

The Python side is intentionally responsible for orchestration only: it checks
paths, calls the Julia optimizer, then reads the predictions and reports the
classification accuracy. Use --method to switch optimizers.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN_X = ROOT / "datasets" / "MNIST-Train-Samples.csv"
DEFAULT_TRAIN_Y = ROOT / "datasets" / "MNIST-Train-Labels.csv"
DEFAULT_TEST_X = ROOT / "datasets" / "MNIST-Test-Samples.csv"
DEFAULT_TEST_Y = ROOT / "datasets" / "MNIST-Test-Labels.csv"
SCRIPT_BY_METHOD = {
    "admm": ROOT / "julia" / "admm.jl",
    "derivative-free": ROOT / "julia" / "derivative_free.jl",
    "gd": ROOT / "julia" / "gradient_descent.jl",
    "subgradient": ROOT / "julia" / "subgradient_descent.jl",
    "conjugate-direction": ROOT / "julia" / "conjugate_direction.jl",
    "conjugate-gradient": ROOT / "julia" / "conjugate_gradient.jl",
    "quasi-newton": ROOT / "julia" / "quasi_newton.jl",
    "sgd": ROOT / "julia" / "sgd.jl",
    "newton": ROOT / "julia" / "newton.jl",
    "damped-newton": ROOT / "julia" / "damped_newton.jl",
    "cubic-newton": ROOT / "julia" / "cubic_newton.jl",
    "krylov": ROOT / "julia" / "krylov.jl",
    "pso": ROOT / "julia" / "particle_swarm.jl",
    "genetic": ROOT / "julia" / "genetic_algorithm.jl",
}
DEFAULT_OUTPUT = ROOT / "predictions.csv"
DEFAULT_HISTORY_OUTPUT = ROOT / "admm_history.csv"
DEFAULT_POINTS_PLOT = ROOT / "iteration_points.svg"
DEFAULT_CONVERGENCE_PLOT = ROOT / "convergence_curve.svg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a classifier with a Julia optimizer."
    )
    parser.add_argument(
        "--method",
        choices=sorted(SCRIPT_BY_METHOD),
        default="admm",
        help="选择 Julia 实现的优化方法。",
    )
    parser.add_argument("--train-x", type=Path, default=DEFAULT_TRAIN_X)
    parser.add_argument("--train-y", type=Path, default=DEFAULT_TRAIN_Y)
    parser.add_argument("--test-x", type=Path, default=DEFAULT_TEST_X)
    parser.add_argument("--test-y", type=Path, default=DEFAULT_TEST_Y)
    parser.add_argument(
        "--julia-script",
        type=Path,
        default=None,
        help="覆盖 --method 对应的 Julia 脚本，通常不需要设置。",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--history-output", type=Path, default=DEFAULT_HISTORY_OUTPUT)
    parser.add_argument("--points-plot", type=Path, default=DEFAULT_POINTS_PLOT)
    parser.add_argument("--convergence-plot", type=Path, default=DEFAULT_CONVERGENCE_PLOT)
    parser.add_argument("--lambda", dest="lambda_", type=float, default=1e-2)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--step-size", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--sgd-variant",
        choices=["sgd", "momentum", "adagrad", "rmsprop", "adam"],
        default="adam",
        help="当 --method=sgd 时选择随机梯度下降改进算法。",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"找不到文件: {path}")


def read_single_column_ints(path: Path) -> list[int]:
    labels: list[int] = []
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        for row in reader:
            if not row:
                continue
            labels.append(int(float(row[0])))
    return labels


def build_julia_command(args: argparse.Namespace) -> list[str]:
    julia_exe = shutil.which("julia")
    if julia_exe is None:
        raise RuntimeError(
            "未找到 Julia 可执行程序。请先安装 Julia，并确保 `julia` 已加入 PATH。"
        )

    julia_script = args.julia_script or SCRIPT_BY_METHOD[args.method]
    return [
        julia_exe,
        str(julia_script),
        "--train-x",
        str(args.train_x),
        "--train-y",
        str(args.train_y),
        "--test-x",
        str(args.test_x),
        "--output",
        str(args.output),
        "--history-output",
        str(args.history_output),
        "--points-plot",
        str(args.points_plot),
        "--convergence-plot",
        str(args.convergence_plot),
        "--lambda",
        str(args.lambda_),
        "--rho",
        str(args.rho),
        "--max-iter",
        str(args.max_iter),
        "--tol",
        str(args.tol),
        "--step-size",
        str(args.step_size),
        "--batch-size",
        str(args.batch_size),
        "--sgd-variant",
        args.sgd_variant,
        "--seed",
        str(args.seed),
    ]


def accuracy(predictions: list[int], labels: list[int]) -> float:
    if len(predictions) != len(labels):
        raise ValueError(
            f"预测数量({len(predictions)})与测试标签数量({len(labels)})不一致。"
        )
    correct = sum(pred == label for pred, label in zip(predictions, labels))
    return correct / len(labels)


def main() -> int:
    args = parse_args()
    julia_script = args.julia_script or SCRIPT_BY_METHOD[args.method]

    for path in [args.train_x, args.train_y, args.test_x, args.test_y, julia_script]:
        require_file(path)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.history_output.parent.mkdir(parents=True, exist_ok=True)
    args.points_plot.parent.mkdir(parents=True, exist_ok=True)
    args.convergence_plot.parent.mkdir(parents=True, exist_ok=True)

    print(f"正在调用 Julia 优化器训练模型，method={args.method}...")
    command = build_julia_command(args)
    subprocess.run(command, check=True)

    predictions = read_single_column_ints(args.output)
    test_labels = read_single_column_ints(args.test_y)
    score = accuracy(predictions, test_labels)

    print(f"预测文件: {args.output}")
    print(f"优化方法: {args.method}")
    print(f"迭代历史: {args.history_output}")
    print(f"迭代点图: {args.points_plot}")
    print(f"收敛曲线图: {args.convergence_plot}")
    print(f"测试样本数: {len(test_labels)}")
    print(f"分类准确率: {score:.4%}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"运行失败: {exc}", file=sys.stderr)
        raise SystemExit(1)
