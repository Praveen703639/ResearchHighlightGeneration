import json
from pathlib import Path
from statistics import mean

from rouge_score import rouge_scorer

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "outputs" / "flan_t5_small" / "evaluation"

INPUT_FILE = EVAL_DIR / "baseline_predictions.jsonl"
PER_EXAMPLE_FILE = EVAL_DIR / "baseline_per_example_rouge.jsonl"
SUMMARY_FILE = EVAL_DIR / "baseline_rouge_summary.json"

METRICS = ["rouge1", "rouge2", "rougeL"]

def load_jsonl(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]

def main():
    print("=" * 65)
    print("PRETRAINED BASELINE ROUGE EVALUATION")
    print("=" * 65)

    records = load_jsonl(INPUT_FILE)
    print(f"Predictions loaded: {len(records)}")

    scorer = rouge_scorer.RougeScorer(
        METRICS,
        use_stemmer=True
    )

    per_example_results = []

    for index, record in enumerate(records, start=1):
        prediction = record["prediction"]
        references = record["references"]

        if not prediction.strip():
            raise ValueError(
                f"Empty prediction at record {index}: {record['paper_id']}"
            )

        if not references:
            raise ValueError(
                f"Missing references at record {index}: {record['paper_id']}"
            )

        best_scores = {}

        # Independently select the reference with the highest F1
        # for each ROUGE metric.
        for metric in METRICS:
            candidate_scores = [
                scorer.score(reference, prediction)[metric]
                for reference in references
            ]

            best_index = max(
                range(len(candidate_scores)),
                key=lambda i: candidate_scores[i].fmeasure
            )

            selected = candidate_scores[best_index]

            best_scores[metric] = {
                "precision": selected.precision,
                "recall": selected.recall,
                "fmeasure": selected.fmeasure,
                "selected_reference_index": best_index
            }

        per_example_results.append({
            "paper_id": record["paper_id"],
            "title": record["title"],
            "rouge": best_scores
        })

        if index % 100 == 0:
            print(f"Evaluated: {index}/{len(records)}")

    # Macro-average across all test papers.
    summary = {
        "evaluation_method": (
            "Best-reference ROUGE: independently select the reference "
            "with the highest F1 for each metric, then macro-average "
            "precision, recall, and F1 across test papers."
        ),
        "evaluated_papers": len(per_example_results),
        "metrics": {}
    }

    for metric in METRICS:
        summary["metrics"][metric] = {
            "precision": mean(
                item["rouge"][metric]["precision"]
                for item in per_example_results
            ),
            "recall": mean(
                item["rouge"][metric]["recall"]
                for item in per_example_results
            ),
            "f1": mean(
                item["rouge"][metric]["fmeasure"]
                for item in per_example_results
            )
        }

    with PER_EXAMPLE_FILE.open("w", encoding="utf-8") as file:
        for item in per_example_results:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    with SUMMARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("BASELINE ROUGE RESULTS")
    print("=" * 65)

    for metric in METRICS:
        values = summary["metrics"][metric]

        print(f"\n{metric.upper()}")
        print(f"Precision: {values['precision']:.4f}")
        print(f"Recall:    {values['recall']:.4f}")
        print(f"F1 Score:  {values['f1']:.4f}")

    print("\nEvaluated papers:", len(per_example_results))
    print("Per-example output:", PER_EXAMPLE_FILE)
    print("Summary output:", SUMMARY_FILE)
    print("\nBASELINE ROUGE EVALUATION COMPLETED SUCCESSFULLY.")

if __name__ == "__main__":
    main()
