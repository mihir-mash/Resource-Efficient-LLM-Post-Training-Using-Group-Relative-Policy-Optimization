"""
BASELINE ("WITHOUT FEEDBACK") EVALUATION
-----------------------------------------
Loads the raw model (no LoRA, no GRPO, no reward signal at all)
and scores it zero-shot on a slice of the Indic-MMLU test set.

This does NOT train anything. Run it once to get your "before" number,
then run train_grpo.py separately to get the "after" (with-feedback) number.

Usage:
    python baseline_eval.py
    python baseline_eval.py --num_samples 200 --skip_if_exists
"""
import argparse
import os

from datasets import load_dataset

from config import DATASET_ID, DATASET_CONFIG, OUTPUT_DIR, BASELINE_EVAL_SIZE
from common import (
    load_tokenizer,
    load_base_model_4bit,
    build_baseline_prompt,
    run_evaluation,
    save_json,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=BASELINE_EVAL_SIZE,
                         help="How many test examples to evaluate on.")
    parser.add_argument("--skip_if_exists", action="store_true",
                         help="Skip evaluation if baseline_results.json already exists.")
    args = parser.parse_args()

    results_path = os.path.join(OUTPUT_DIR, "baseline_results.json")
    if args.skip_if_exists and os.path.exists(results_path):
        print(f"Baseline results already exist at {results_path}, skipping. "
              f"(remove --skip_if_exists to re-run)")
        return

    print("Loading baseline evaluation dataset...")
    baseline_dataset = load_dataset(
        DATASET_ID, DATASET_CONFIG, split=f"test[:{args.num_samples}]"
    )
    print("Baseline evaluation examples:", len(baseline_dataset))

    tokenizer = load_tokenizer()
    # use_cache=True: this is pure inference, no training happens here.
    # Loading with use_cache=False (the training default) is the confirmed
    # cause of garbled, input-independent generation output.
    model = load_base_model_4bit(use_cache=True)
    print("Confirmed model.config.use_cache:", model.config.use_cache)

    print("\n=== BASELINE (WITHOUT FEEDBACK) EVALUATION ===")
    accuracy, correct, total, no_answer, results = run_evaluation(
        model, tokenizer, baseline_dataset, lambda item: build_baseline_prompt(item, tokenizer)
    )

    print(f"\nBaseline Score: {correct}/{total} ({accuracy:.2f}%)")
    print(f"No valid answer extracted: {no_answer}/{total}")

    save_json(results, results_path)
    save_json(
        {"accuracy": accuracy, "correct": correct, "total": total, "no_answer": no_answer},
        os.path.join(OUTPUT_DIR, "baseline_summary.json"),
    )


if __name__ == "__main__":
    main()