"""Standalone CLI runner for batch-scoring essays against ASAP-AES-style
CSV data (columns: essay, human_score) and reporting agreement metrics."""
import argparse
import csv
import json
import sys

from pipeline import AESNovaPipeline


def load_csv(path: str):
    essays, human_scores = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            essays.append(row["essay"])
            human_scores.append(float(row["human_score"]))
    return essays, human_scores


def main():
    parser = argparse.ArgumentParser(description="Run AES-Nova batch scoring on a CSV of essays.")
    parser.add_argument("csv_path", nargs="?", default="sample_essays.csv", help="Path to CSV (essay, human_score)")
    parser.add_argument("--prompt", default="Discuss the impact of AI on the IT sector", help="Shared writing prompt")
    parser.add_argument("--rubric", default="general", choices=["general", "academic", "creative"])
    parser.add_argument("--out", default=None, help="Optional path to write JSON results")
    args = parser.parse_args()

    essays, human_scores = load_csv(args.csv_path)
    print(f"Loaded {len(essays)} essays from {args.csv_path}")

    pipeline = AESNovaPipeline()
    result = pipeline.batch_score(essays, prompt=args.prompt, rubric=args.rubric, human_scores=human_scores)

    agreement = result["agreement"]
    print("\n=== Agreement Metrics ===")
    for key in ("qwk", "pearson", "spearman", "rmse", "mae"):
        print(f"  {key.upper()}: {agreement.get(key)}")
    print(f"  Mean Human: {agreement.get('mean_human')}  Mean Machine: {agreement.get('mean_machine')}")
    print(f"  Bias: {agreement.get('bias_flag')}")

    print("\n=== Top Mismatches ===")
    for m in agreement.get("top_mismatches", []):
        print(f"  gap={m['gap']} human={m['human']} machine={m['machine']} :: {m['snippet']}...")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\nFull results written to {args.out}")


if __name__ == "__main__":
    sys.exit(main())
