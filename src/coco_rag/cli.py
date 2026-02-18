from __future__ import annotations

import argparse

from coco_rag.data.prepare import data_main
from coco_rag.eval import eval_main
from coco_rag.report import report_main
from coco_rag.train import train_main
from coco_rag.utils.logging import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="COCO RAG captioning pipeline")
    parser.add_argument("--log-level", default="INFO", help="Logging level")

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_data = subparsers.add_parser("data", help="Download/prepare data and retrieval index")
    p_data.add_argument("--config", default="configs/default.yaml", help="Path to config YAML")

    p_train = subparsers.add_parser("train", help="Train model")
    p_train.add_argument("--config", default="configs/default.yaml", help="Path to config YAML")
    p_train.add_argument("--experiment", default=None, help="Experiment name under configs/experiments")
    p_train.add_argument(
        "--all-experiments",
        action="store_true",
        help="Train all experiments from experiments.eval_list in the config",
    )

    p_eval = subparsers.add_parser("eval", help="Evaluate trained model(s)")
    p_eval.add_argument("--config", default="configs/default.yaml", help="Path to config YAML")
    p_eval.add_argument("--split", default="val", choices=["val", "test"], help="Evaluation split")
    p_eval.add_argument("--experiment", default=None, help="Single experiment name")

    p_report = subparsers.add_parser("report", help="Generate markdown report from results.json")
    p_report.add_argument("--config", default="configs/default.yaml", help="Path to config YAML")
    p_report.add_argument("--results", default=None, help="Optional explicit results.json path")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)

    if args.command == "data":
        data_main(config_path=args.config)
    elif args.command == "train":
        train_main(
            config_path=args.config,
            experiment=args.experiment,
            train_all_eval_list=bool(args.all_experiments),
        )
    elif args.command == "eval":
        eval_main(config_path=args.config, split=args.split, experiment=args.experiment)
    elif args.command == "report":
        report_main(config_path=args.config, results_path=args.results)
    else:  # pragma: no cover - argparse prevents this
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
