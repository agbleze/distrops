import argparse

from distrops.orchestrator.hpo_orchestrator import train_hyperparameter_search
from distrops.orchestrator.train_orchestrator import run_single_train


def parse_args():
    parser = argparse.ArgumentParser(
        description="Distributed training and Hyperparameter Optimization pipeline tool"
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True, help="Available subcommands"
    )

    train_parser = subparsers.add_parser(
        "train", help="Train a model with the provided configuration"
    )
    train_parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the YAML configuration file",
    )

    hpo_parser = subparsers.add_parser(
        "hpo", help="Perform distributed hyperparameter sweep"
    )
    hpo_parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the YAML configuration file",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "train":
        print(f"Running single train pipeline with config: {args.config_path}")
        run_single_train(config_path=args.config_path)
    elif args.command == "hpo":
        print(f"Start Hyperparameter Sweep with {args.config_path}")
        train_hyperparameter_search(config_path=args.config_path)


if __name__ == "__main__":
    res = main()
