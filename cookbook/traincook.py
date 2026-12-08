"""
Cookbook-aligned GRPO training - straight post-training, no SFT warm-start.
Reference: https://huggingface.co/learn/cookbook/en/fine_tuning_llm_grpo_trl

Usage:
    python train_grpo_cookbook.py                # full run
    python train_grpo_cookbook.py --smoke_test    # tiny sanity check first
"""
import os
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import random
import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from configcook import (
    DATASET_ID, DATASET_CONFIG, OUTPUT_DIR, FINAL_MODEL_DIR,
    SEED, GRPO_SUBSET_SIZE, GRPO_TEST_SPLIT,
    MAX_PROMPT_LENGTH, MAX_COMPLETION_LENGTH,
)
from commoncook import (
    load_tokenizer, load_base_model_4bit,
    make_conversation, format_reward, accuracy_reward,
)


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_datasets(subset_size=None):
    print("Loading dataset...")
    raw = load_dataset(DATASET_ID, DATASET_CONFIG, split="test")
    print("Full raw dataset size:", len(raw))

    # cookbook's make_conversation - conversational prompt, no tokenizer needed
    dataset = raw.map(make_conversation)

    size = subset_size if subset_size is not None else GRPO_SUBSET_SIZE
    size = min(size, len(dataset))
    dataset = dataset.shuffle(seed=SEED).select(range(size))
    split = dataset.train_test_split(test_size=GRPO_TEST_SPLIT, seed=SEED)

    train_dataset = split["train"].remove_columns(
        [c for c in split["train"].column_names if c not in ("prompt", "solution")]
    )
    eval_dataset = split["test"].remove_columns(
        [c for c in split["test"].column_names if c not in ("prompt", "solution")]
    )
    print("Train examples:", len(train_dataset), "| Eval examples:", len(eval_dataset))
    return train_dataset, eval_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke_test", action="store_true",
                         help="Tiny sanity run: small subset, few steps.")
    args = parser.parse_args()

    set_all_seeds(SEED)

    tokenizer = load_tokenizer()

    # use_cache=False: this model is about to be trained with gradient
    # checkpointing. Flipped back to True only for post-training eval.
    base_model = load_base_model_4bit(use_cache=False)

    subset_size = 150 if args.smoke_test else None
    train_dataset, eval_dataset = prepare_datasets(subset_size=subset_size)

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    if args.smoke_test:
        training_args = GRPOConfig(
            output_dir=os.path.join(OUTPUT_DIR, "smoke_test"),
            learning_rate=2e-5,
            max_steps=10,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,        # lowered from 2 — 7B is heavier
            gradient_accumulation_steps=4,
            num_generations=4,                    # matches your real 7B run, not the old 4B-era default
            optim="paged_adamw_8bit",
            max_completion_length=128,
            bf16=True,
            fp16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            remove_unused_columns=False,
            logging_steps=1,
            save_strategy="no",
            eval_strategy="no",
            report_to="none",
            seed=SEED,
            temperature=1.0,
            beta=0.3,
        )
    else:
        training_args = GRPOConfig(
            output_dir=OUTPUT_DIR,
            learning_rate=1e-5,
            num_train_epochs=3,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            num_generations=4,                  # lower from 8 — fewer parallel rollouts per prompt
            max_completion_length=MAX_COMPLETION_LENGTH,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="paged_adamw_8bit",
            logging_steps=10,
            save_strategy="steps",
            save_steps=200,
            eval_strategy="steps",
            eval_steps=200,
            save_total_limit=3,
            report_to="none",
            seed=SEED,
            temperature=1.0,
            beta=0.04,
        )
    print("Creating GRPO trainer...")
    trainer = GRPOTrainer(
        model=base_model,
        reward_funcs=[format_reward, accuracy_reward],
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
    )

    print("\n=== STARTING GRPO TRAINING (cookbook-aligned) ===")
    trainer.train()

    if args.smoke_test:
        print("\n*** SMOKE TEST COMPLETE. Nothing saved. Check logs above for non-zero rewards. ***")
        return

    os.makedirs(FINAL_MODEL_DIR, exist_ok=True)
    trainer.save_model(FINAL_MODEL_DIR)
    tokenizer.save_pretrained(FINAL_MODEL_DIR)
    print("Final model saved to:", FINAL_MODEL_DIR)


if __name__ == "__main__":
    main()