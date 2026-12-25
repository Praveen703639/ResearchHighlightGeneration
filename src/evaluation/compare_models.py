import json
from pathlib import Path
from statistics import mean

ROOT = Path("outputs/flan_t5_small/evaluation")

BASELINE_ROUGE = ROOT / "baseline_per_example_rouge.jsonl"
FINETUNED_ROUGE = ROOT / "per_example_rouge.jsonl"
BASELINE_PREDICTIONS = ROOT / "baseline_predictions.jsonl"
FINETUNED_PREDICTIONS = ROOT / "test_predictions.jsonl"

OUTPUT_FILE = ROOT / "comparison_per_paper.jsonl"
SUMMARY_FILE = ROOT / "comparison_summary.json"

def load_jsonl(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]

def index_by_id(records, name):
    result = {}

    for record in records:
        paper_id = record["paper_id"]

        if paper_id in result:
            raise ValueError(f"Duplicate paper ID in {name}: {paper_id}")

        result[paper_id] = record

    return result

CLASSIFICATION_EPSILON = 1e-12

def main():
    print("=" * 65)
    print("PER-PAPER BASELINE VS FINE-TUNED COMPARISON")
    print("=" * 65)

    baseline_rouge = index_by_id(
        load_jsonl(BASELINE_ROUGE), "baseline ROUGE"
    )
    finetuned_rouge = index_by_id(
        load_jsonl(FINETUNED_ROUGE), "fine-tuned ROUGE"
    )
    baseline_predictions = index_by_id(
        load_jsonl(BASELINE_PREDICTIONS), "baseline predictions"
    )
    finetuned_predictions = index_by_id(
        load_jsonl(FINETUNED_PREDICTIONS), "fine-tuned predictions"
    )

    id_sets = [
        set(baseline_rouge),
        set(finetuned_rouge),
        set(baseline_predictions),
        set(finetuned_predictions)
    ]

    if not all(ids == id_sets[0] for ids in id_sets[1:]):
        raise ValueError("Paper IDs do not match across all four files.")

    paper_ids = sorted(id_sets[0])

    if len(paper_ids) != 618:
        raise ValueError(f"Expected 618 papers, found {len(paper_ids)}.")

    results = []

    for paper_id in paper_ids:
        br = baseline_rouge[paper_id]
        fr = finetuned_rouge[paper_id]
        bp = baseline_predictions[paper_id]
        fp = finetuned_predictions[paper_id]

        if br["title"] != fr["title"]:
            raise ValueError(f"Title mismatch: {paper_id}")

        if bp["title"] != fp["title"]:
            raise ValueError(f"Prediction title mismatch: {paper_id}")

        if bp["references"] != fp["references"]:
            raise ValueError(f"Reference mismatch: {paper_id}")

        baseline_f1 = br["rouge"]["rougeL"]["fmeasure"]
        finetuned_f1 = fr["rouge"]["rougeL"]["fmeasure"]
        delta = finetuned_f1 - baseline_f1

        results.append({
            "paper_id": paper_id,
            "title": fr["title"],
            "baseline_rougeL_f1": baseline_f1,
            "finetuned_rougeL_f1": finetuned_f1,
            "rougeL_f1_delta": delta,
            "baseline_prediction": bp["prediction"],
            "finetuned_prediction": fp["prediction"],
            "references": bp["references"],
            "reference_count": len(bp["references"])
        })

    results.sort(key=lambda x: x["rougeL_f1_delta"])

    improvements = [
        r for r in results
        if r["rougeL_f1_delta"] > CLASSIFICATION_EPSILON
    ]
    regressions = [
        r for r in results
        if r["rougeL_f1_delta"] < -CLASSIFICATION_EPSILON
    ]
    unchanged = [
        r for r in results
        if abs(r["rougeL_f1_delta"]) <= CLASSIFICATION_EPSILON
    ]

    top_improvements = sorted(
        results, key=lambda x: x["rougeL_f1_delta"], reverse=True
    )[:10]

    top_regressions = results[:10]

    # Deterministically select ten examples spread across the
    # complete sorted performance range.
    representative_indices = [
        round(i * (len(results) - 1) / 9)
        for i in range(10)
    ]
    representative = [results[i] for i in representative_indices]

    summary = {
        "classification_epsilon": CLASSIFICATION_EPSILON,
        "classification_rule": "improved if delta > epsilon; regressed if delta < -epsilon; otherwise unchanged",
        "evaluated_papers": len(results),
        "improved_papers": len(improvements),
        "regressed_papers": len(regressions),
        "unchanged_papers": len(unchanged),
        "mean_baseline_rougeL_f1": mean(
            r["baseline_rougeL_f1"] for r in results
        ),
        "mean_finetuned_rougeL_f1": mean(
            r["finetuned_rougeL_f1"] for r in results
        ),
        "mean_rougeL_f1_delta": mean(
            r["rougeL_f1_delta"] for r in results
        ),
        "top_10_improvements": top_improvements,
        "top_10_regressions": top_regressions,
        "10_representative_examples": representative
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    with SUMMARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    def print_group(title, group):
        print("\n" + title)
        print("-" * 65)

        for i, item in enumerate(group, start=1):
            print(
                f"{i:2}. Delta: {item['rougeL_f1_delta']:+.4f} | "
                f"Baseline: {item['baseline_rougeL_f1']:.4f} | "
                f"Fine-tuned: {item['finetuned_rougeL_f1']:.4f}"
            )
            print("    ", item["title"])

    print("\nVALIDATION")
    print("Matched papers:", len(results))
    print("Improved:", len(improvements))
    print("Regressed:", len(regressions))
    print("Unchanged:", len(unchanged))

    print("\nOVERALL PER-PAPER ROUGE-L")
    print(f"Mean baseline F1:   {summary['mean_baseline_rougeL_f1']:.4f}")
    print(f"Mean fine-tuned F1: {summary['mean_finetuned_rougeL_f1']:.4f}")
    print(f"Mean F1 difference: {summary['mean_rougeL_f1_delta']:+.4f}")

    print_group("TOP 10 IMPROVEMENTS", top_improvements)
    print_group("TOP 10 REGRESSIONS", top_regressions)
    print_group("10 REPRESENTATIVE EXAMPLES", representative)

    print("\nOUTPUT FILES")
    print(OUTPUT_FILE.resolve())
    print(SUMMARY_FILE.resolve())

    print("\nALL COMPARISON CHECKS PASSED.")

if __name__ == "__main__":
    main()
