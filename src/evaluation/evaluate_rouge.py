import json
import statistics

from pathlib import Path
from rouge_score import rouge_scorer


ROOT = Path(__file__).resolve().parents[2]

PREDICTION_FILE = (
    ROOT / "outputs" / "flan_t5_small"
    / "evaluation" / "test_predictions.jsonl"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "flan_t5_small"
    / "evaluation"
)

PER_EXAMPLE_FILE = OUTPUT_DIR / "per_example_rouge.jsonl"
SUMMARY_FILE = OUTPUT_DIR / "rouge_summary.json"

METRICS = ["rouge1", "rouge2", "rougeL"]


def main():

    print("=" * 65)
    print("MULTI-REFERENCE ROUGE EVALUATION")
    print("=" * 65)

    records = []

    with PREDICTION_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    if len(records) != 618:
        raise ValueError(
            f"Expected 618 records, found {len(records)}"
        )

    print("\nLoaded predictions:", len(records))

    scorer = rouge_scorer.RougeScorer(
        METRICS,
        use_stemmer=True
    )

    per_example_results = []

    for index, record in enumerate(records):

        prediction = record["prediction"].strip()
        references = [
            ref.strip()
            for ref in record["references"]
            if ref.strip()
        ]

        if not prediction or not references:
            raise ValueError(
                f"Invalid data at index {index}"
            )

        reference_scores = [
            scorer.score(reference, prediction)
            for reference in references
        ]

        best_scores = {}

        for metric in METRICS:

            best = max(
                reference_scores,
                key=lambda score: score[metric].fmeasure
            )

            best_scores[metric] = {
                "precision": best[metric].precision,
                "recall": best[metric].recall,
                "fmeasure": best[metric].fmeasure
            }

        per_example_results.append({
            "paper_id": record["paper_id"],
            "title": record["title"],
            "reference_count": len(references),
            "prediction": prediction,
            "rouge": best_scores
        })

        if (index + 1) % 100 == 0:
            print(
                f"Evaluated: {index + 1}/{len(records)}"
            )

    # Calculate macro averages from stored per-paper results.
    summary = {}

    for metric in METRICS:

        summary[metric] = {
            "precision": statistics.mean(
                result["rouge"][metric]["precision"]
                for result in per_example_results
            ),
            "recall": statistics.mean(
                result["rouge"][metric]["recall"]
                for result in per_example_results
            ),
            "fmeasure": statistics.mean(
                result["rouge"][metric]["fmeasure"]
                for result in per_example_results
            )
        }

    # Save individual paper results.
    with PER_EXAMPLE_FILE.open(
        "w", encoding="utf-8"
    ) as file:

        for result in per_example_results:
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    # Save summary.
    output_summary = {
        "model": "google/flan-t5-small (fine-tuned)",
        "evaluation_dataset": "SciTLDR-A test",
        "number_of_examples": len(records),
        "reference_aggregation": (
            "Maximum F1 across references, separately "
            "for each ROUGE metric"
        ),
        "aggregation": "Macro average across test examples",
        "rouge": summary
    }

    with SUMMARY_FILE.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            output_summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("ROUGE EVALUATION RESULTS")
    print("=" * 65)

    for metric in METRICS:

        result = summary[metric]

        print(f"\n{metric.upper()}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall:    {result['recall']:.4f}")
        print(f"F1 Score:  {result['fmeasure']:.4f}")

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)

    print("Evaluated papers:", len(per_example_results))
    print("Per-paper results:", PER_EXAMPLE_FILE)
    print("Summary:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
