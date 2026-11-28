import argparse

from .core import load_predictions
from .reports import export_comparison, export_report


def main():
    parser = argparse.ArgumentParser(description="Evaluate numeric MRI labels without assuming disease names.")
    sub = parser.add_subparsers(dest="command", required=True)
    single = sub.add_parser("evaluate")
    single.add_argument("predictions")
    single.add_argument("--output", required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("baseline")
    compare.add_argument("adapted")
    compare.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        if args.command == "evaluate":
            result = export_report(load_predictions(args.predictions), args.output)
            print(result["metrics"])
        else:
            result = export_comparison(load_predictions(args.baseline), load_predictions(args.adapted), args.output)
            print(result["delta_adapted_minus_pretrained"])
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Evaluation failed: {exc}\n")
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
