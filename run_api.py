"""Run the API matrix through the shared batch runner."""
import argparse

from run_batch import add_matrix_arguments, run_matrix


def main():
    parser = argparse.ArgumentParser(description="Run the configured API experiment matrix.")
    add_matrix_arguments(parser)
    args = parser.parse_args()
    run_matrix(
        config_path=args.config,
        protocol_name=args.protocol,
        datasets=args.dataset,
        score_function=args.score_function,
        matrix_section="api_experiments",
    )


if __name__ == "__main__":
    main()
