import json
import random
from pathlib import Path
from statistics import mean, median, stdev

INPUT = Path(
    "outputs/flan_t5_small/evaluation/comparison_per_paper.jsonl"
)

OUTPUT = Path(
    "outputs/flan_t5_small/evaluation/statistical_analysis.json"
)

SEED = 42
N_BOOTSTRAP = 10000
CLASSIFICATION_EPSILON = 1e-12

def main():
    with INPUT.open("r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    deltas = [r["rougeL_f1_delta"] for r in records]

    if len(deltas) != 618:
        raise ValueError(f"Expected 618 papers, found {len(deltas)}")

    rng = random.Random(SEED)
    bootstrap_means = []

    for _ in range(N_BOOTSTRAP):
        sample = [
            deltas[rng.randrange(len(deltas))]
            for _ in range(len(deltas))
        ]
        bootstrap_means.append(mean(sample))

    bootstrap_means.sort()

    lower_index = int(0.025 * N_BOOTSTRAP)
    upper_index = int(0.975 * N_BOOTSTRAP)

    improved = sum(d > CLASSIFICATION_EPSILON for d in deltas)
    regressed = sum(d < -CLASSIFICATION_EPSILON for d in deltas)
    unchanged = sum(abs(d) <= CLASSIFICATION_EPSILON for d in deltas)

    results = {
        "classification_epsilon": CLASSIFICATION_EPSILON,
        "classification_rule": "improved if delta > epsilon; regressed if delta < -epsilon; otherwise unchanged",
        "test_papers": len(deltas),
        "bootstrap_iterations": N_BOOTSTRAP,
        "random_seed": SEED,
        "mean_delta": mean(deltas),
        "median_delta": median(deltas),
        "standard_deviation": stdev(deltas),
        "bootstrap_95_percent_confidence_interval": {
            "lower": bootstrap_means[lower_index],
            "upper": bootstrap_means[upper_index]
        },
        "improved": improved,
        "regressed": regressed,
        "unchanged": unchanged,
        "improved_percentage": improved / len(deltas) * 100,
        "regressed_percentage": regressed / len(deltas) * 100,
        "unchanged_percentage": unchanged / len(deltas) * 100
    }

    with OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("=" * 65)
    print("PAIRED BOOTSTRAP STATISTICAL ANALYSIS")
    print("=" * 65)

    print("Test papers:", len(deltas))
    print("Bootstrap iterations:", N_BOOTSTRAP)
    print(f"Mean improvement: {results['mean_delta']:+.4f}")
    print(f"Median improvement: {results['median_delta']:+.4f}")
    print(f"Standard deviation: {results['standard_deviation']:.4f}")

    ci = results["bootstrap_95_percent_confidence_interval"]

    print("\n95% Bootstrap Confidence Interval")
    print(f"Lower: {ci['lower']:+.4f}")
    print(f"Upper: {ci['upper']:+.4f}")

    print("\nPaper-level outcomes")
    print(f"Improved: {improved} ({results['improved_percentage']:.2f}%)")
    print(f"Regressed: {regressed} ({results['regressed_percentage']:.2f}%)")
    print(f"Unchanged: {unchanged} ({results['unchanged_percentage']:.2f}%)")

    if ci["lower"] > 0:
        print("\nThe 95% bootstrap interval excludes zero.")
    else:
        print("\nThe 95% bootstrap interval includes zero.")

    print("\nSaved:", OUTPUT.resolve())

if __name__ == "__main__":
    main()
