"""
Designed to be run in stages so you never have to redo earlier work:

    # first time
    python train_grpo.py

    # if it crashed / you stopped it, resume GRPO from the latest checkpoint
    python train_grpo.py --resume_from_checkpoint auto

    # resume from a specific checkpoint folder
    python train_grpo.py --resume_from_checkpoint /path/to/checkpoint-400

    # skip the SFT warm-start stage entirely (e.g. you already have an
    # SFT-warmed LoRA checkpoint and just want to (re)run GRPO)
    python train_grpo.py --skip_sft

    # only run the final evaluation on an already-trained final_model
    python train_grpo.py --eval_only

    # RECOMMENDED before any real run: a fast end-to-end sanity check
    # (tiny data, few steps, prints raw generations) that catches a broken
    # <think>/<answer> format in minutes instead of after hours of training
    python train_grpo.py --smoke_test
"""
import os
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import gc
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import random
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from huggingface_hub import login
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import GRPOConfig, GRPOTrainer

from config import (
    DATASET_ID,
    DATASET_CONFIG,
    OUTPUT_DIR,
    FINAL_MODEL_DIR,
    SFT_WARMSTART_DIR,
    SEED,
    GRPO_SUBSET_SIZE,
    GRPO_TEST_SPLIT,
    MAX_SFT_LEN,
)
from common import (
    load_tokenizer,
    load_base_model_4bit,
    build_grpo_prompt,
    format_mmlu,
    mmlu_format_reward,
    mmlu_accuracy_reward,
    run_evaluation,
    save_json,
    log_canary_generations,
)


class CanaryCallback(TrainerCallback):
    """Every `every_n_steps` GRPO steps, greedy-generate on a few fixed eval
    examples and print raw output. This is the early-warning system: if the
    model still isn't producing <think>/<answer> tags after a few hundred
    steps, you'll see it in the logs immediately instead of discovering it
    only at the final evaluation after hours of training."""

    def __init__(self, model, tokenizer, canary_examples, every_n_steps=50):
        self.model = model
        self.tokenizer = tokenizer
        self.canary_examples = canary_examples
        self.every_n_steps = every_n_steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step > 0 and state.global_step % self.every_n_steps == 0:
            log_canary_generations(
                self.model, self.tokenizer, self.canary_examples,
                tag=f"step {state.global_step}",
            )
        return control


def set_all_seeds(seed):
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

_SFT_REASONING_TEMPLATES = [
    "दिए गए विकल्पों का विश्लेषण करने पर, सही उत्तर {letter} प्रतीत होता है।",
    "प्रश्न पर विचार करने पर, विकल्प {letter} सबसे उपयुक्त उत्तर है।",
    "सभी विकल्पों की जाँच करने पर, {letter} सही उत्तर है।",
    "इस प्रश्न का सही उत्तर विकल्प {letter} है।",
]

def build_sft_example(example, tokenizer):
    import random
    gold_letter = example["solution"]
    template = random.choice(_SFT_REASONING_TEMPLATES)
    reasoning = template.format(letter=gold_letter)
    completion = f"<think>{reasoning}</think><answer>{gold_letter}</answer>"
    prompt_text = example["prompt"] + " "
    full_text = prompt_text + completion + tokenizer.eos_token
    # keep prompt_text's character length so we can mask by offset, not by
    # re-tokenizing it separately (that re-tokenization can merge/split
    # differently at the boundary and silently swallow the first completion
    # token(s), e.g. "<think>", into the masked region)
    return {"text": full_text, "prompt_char_len": len(prompt_text)}


def tokenize_sft(example, tokenizer):
    full = tokenizer(
        example["text"],
        truncation=True,
        max_length=MAX_SFT_LEN,
        return_offsets_mapping=True,
    )
    offsets = full.pop("offset_mapping")
    prompt_char_len = example["prompt_char_len"]

    labels = list(full["input_ids"])
    for i, (start, end) in enumerate(offsets):
        if end <= prompt_char_len:
            labels[i] = -100
        else:
            break
    full["labels"] = labels

    '''
    if not hasattr(tokenize_sft, "_debug_printed"):
        tokenize_sft._debug_printed = True
        print("=" * 60)
        print("FULL TEXT:", repr(example["text"]))
        print("PROMPT_CHAR_LEN:", prompt_char_len)
        print("NUM TOKENS:", len(full["input_ids"]))
        print("OFFSETS (first 20):", offsets[:20])
        unmasked_ids = [tid for tid, lab in zip(full["input_ids"], labels) if lab != -100]
        print("NUM UNMASKED TOKENS:", len(unmasked_ids))
        print("SUPERVISED (unmasked) TEXT:", repr(tokenizer.decode(unmasked_ids)))
        print("=" * 60)
    '''

    return full

@dataclass
class SFTDataCollator:
    tokenizer: Any
    pad_to_multiple_of: int = None

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        labels = [f.pop("labels") for f in features]
        batch = self.tokenizer.pad(
            features, padding=True, pad_to_multiple_of=self.pad_to_multiple_of, return_tensors="pt"
        )
        max_len = batch["input_ids"].shape[1]
        padded_labels = []
        for label in labels:
            pad_len = max_len - len(label)
            if self.tokenizer.padding_side == "left":
                padded_labels.append([-100] * pad_len + label)
            else:
                padded_labels.append(label + [-100] * pad_len)
        batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
        return batch


def prepare_datasets(tokenizer, subset_size=None):
    print("Loading full training data...")
    train_dataset_raw = load_dataset(DATASET_ID, DATASET_CONFIG, split="test")
    print("Full raw dataset size:", len(train_dataset_raw))

    full_dataset = train_dataset_raw.map(lambda ex: format_mmlu(ex, tokenizer), desc="Formatting MMLU Hindi dataset")
    size = subset_size if subset_size is not None else GRPO_SUBSET_SIZE
    size = min(size, len(full_dataset))
    subset_dataset = full_dataset.shuffle(seed=SEED).select(range(size))
    split_dataset = subset_dataset.train_test_split(test_size=GRPO_TEST_SPLIT, seed=SEED)

    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]
    print("Train examples:", len(train_dataset), "| Eval examples:", len(eval_dataset))
    return train_dataset, eval_dataset

def run_final_evaluation(model, tokenizer, eval_dataset):
    model.config.use_cache = True
    print("\n=== FINAL EVALUATION (WITH FEEDBACK MODEL) ===")
    accuracy, correct, total, no_answer, results = run_evaluation(
        model, tokenizer, eval_dataset, lambda item: build_grpo_prompt(item, tokenizer), max_new_tokens=256
    )
    print(f"\nFinal Score on Test Set: {correct}/{total} ({accuracy:.2f}%)")
    print(f"No valid answer extracted: {no_answer}/{total}")

    save_json(results, os.path.join(OUTPUT_DIR, "final_test_results.json"))
    save_json(
        {"accuracy": accuracy, "correct": correct, "total": total, "no_answer": no_answer},
        os.path.join(OUTPUT_DIR, "final_summary.json"),
    )

def run_sft_warmstart(model, tokenizer, train_dataset, max_epochs=3, learning_rate=3e-5,
                       target_pass_rate=0.8, canary_n=5):
    """
    Trains SFT warm-start incrementally, one epoch at a time, checking canary
    pass rate after each epoch. Stops as soon as `target_pass_rate` fraction
    of canaries produce correct <think>/<answer> format, instead of blindly
    running a fixed epoch count that risks over-flattening the policy
    (verified failure mode: entropy collapse to ~0.08-0.10 with too many
    SFT gradient steps on repetitive templated data).
    """
    print("\n=== SFT WARM-START (teaching the <think>/<answer> format) ===")
    sft_dataset = train_dataset.map(
        lambda ex: build_sft_example(ex, tokenizer), desc="Building SFT warm-start examples"
    )
    sft_tokenized = sft_dataset.map(
        lambda ex: tokenize_sft(ex, tokenizer),
        remove_columns=sft_dataset.column_names,
        desc="Tokenizing SFT examples",
    )

    canary_examples = [train_dataset[i] for i in range(min(canary_n, len(train_dataset)))]

    for epoch_num in range(1, max_epochs + 1):
        print(f"\n--- SFT epoch {epoch_num}/{max_epochs} ---")
        sft_args = TrainingArguments(
            output_dir=SFT_WARMSTART_DIR,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            num_train_epochs=1,          # always exactly 1 epoch per call
            learning_rate=learning_rate,
            bf16=True,
            logging_steps=10,
            save_strategy="no",          # don't checkpoint every partial epoch
            report_to="none",
            seed=SEED,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )

        sft_trainer = Trainer(
            model=model,
            args=sft_args,
            train_dataset=sft_tokenized,
            data_collator=SFTDataCollator(tokenizer=tokenizer),
        )
        sft_trainer.train()

        n_ok = log_canary_generations(model, tokenizer, canary_examples, tag=f"post-SFT epoch {epoch_num}", n=canary_n)
        pass_rate = n_ok / min(canary_n, len(canary_examples))
        print(f"Epoch {epoch_num} canary pass rate: {pass_rate:.2f} (target: {target_pass_rate:.2f})")

        if pass_rate >= target_pass_rate:
            print(f"Target pass rate reached after {epoch_num} epoch(s) — stopping SFT early.")
            break
    else:
        print(
            f"\n*** WARNING: reached max_epochs={max_epochs} without hitting "
            f"target_pass_rate={target_pass_rate}. Format may still be unreliable. "
            f"Proceeding anyway, but check the canary logs above before trusting GRPO reward. ***\n"
        )

    print("SFT warm-start complete.")

    sft_final_dir = os.path.join(SFT_WARMSTART_DIR, "final")
    model.save_pretrained(sft_final_dir)
    tokenizer.save_pretrained(sft_final_dir)
    print(f"SFT-warmed adapter saved to: {sft_final_dir}")

    # Final confirmation check (kept for consistency with original warning message)
    n_ok = log_canary_generations(model, tokenizer, canary_examples, tag="post-SFT final")
    if n_ok == 0:
        print(
            "\n*** WARNING: 0/5 canary generations used the correct <think>/<answer> "
            "format after SFT warm-start. GRPO reward will likely be ~0 for a long time "
            "if you proceed. Consider: more SFT epochs, higher LR, more/varied SFT "
            "examples, or checking the chat_template warning above. ***\n"
        )

def find_latest_checkpoint(output_dir):
    if not os.path.isdir(output_dir):
        return None
    checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda d: int(d.split("-")[-1]))
    return os.path.join(output_dir, checkpoints[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                         help="'auto' to resume from latest checkpoint in OUTPUT_DIR, "
                              "or an explicit checkpoint path.")
    parser.add_argument("--skip_sft", action="store_true",
                         help="Skip the SFT warm-start stage.")
    parser.add_argument("--eval_only", action="store_true",
                         help="Skip all training, just load FINAL_MODEL_DIR and evaluate it.")
    parser.add_argument("--smoke_test", action="store_true",
                         help="Fast end-to-end sanity run: ~20 examples, 1 SFT epoch, "
                              "a handful of GRPO steps. Prints raw generations throughout. "
                              "Run this BEFORE a real training run to catch a broken "
                              "<think>/<answer> format in minutes, not hours.")
    parser.add_argument("--canary_every", type=int, default=50,
                         help="During GRPO, print sample generations every N steps "
                              "so format-learning failures are visible immediately.")
    args = parser.parse_args()

    set_all_seeds(SEED)

    try:
        from huggingface_hub import whoami
        print("HF user:", whoami())
    except Exception:
        print("Not logged in to Hugging Face. Run `huggingface-cli login` first "
              "if the model/dataset is gated.")

    tokenizer = load_tokenizer()
    print("Is fast tokenizer:", tokenizer.is_fast)

    # -------------------------------------------------------------------
    # Eval-only fast path: just score an already-trained final model
    # -------------------------------------------------------------------
    if args.eval_only:
        print(f"Loading trained model from {FINAL_MODEL_DIR} for evaluation...")
        model = AutoModelForCausalLM.from_pretrained(
            FINAL_MODEL_DIR, device_map="auto", torch_dtype=torch.bfloat16, trust_remote_code=True
        )
        model.config.use_cache = True
        _, eval_dataset = prepare_datasets(tokenizer)
        run_final_evaluation(model, tokenizer, eval_dataset)
        return

    base_model = load_base_model_4bit(use_cache=False)

    if args.smoke_test:
        print("\n*** SMOKE TEST MODE: tiny data, few steps, sanity-check only. ***\n")
        train_dataset, eval_dataset = prepare_datasets(tokenizer, subset_size=150)
    else:
        train_dataset, eval_dataset = prepare_datasets(tokenizer)

    print("Preparing model for k-bit training...")
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    if not args.skip_sft:
        lora_config = LoraConfig(
            task_type="CAUSAL_LM",
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lora_config)
        model.print_trainable_parameters()
        run_sft_warmstart(model, tokenizer, train_dataset)
    else:
        sft_final_dir = os.path.join(SFT_WARMSTART_DIR, "final")
        if os.path.isdir(sft_final_dir):
            print(f"Loading existing SFT-warmed adapter from {sft_final_dir}")
            from peft import PeftModel
            model = PeftModel.from_pretrained(base_model, sft_final_dir, is_trainable=True)
            model.print_trainable_parameters()
        else:
            print("--skip_sft set but no saved SFT checkpoint found; proceeding on base model.")
            # Fallback if no SFT adapter exists
            lora_config = LoraConfig(
                task_type="CAUSAL_LM",
                r=32,
                lora_alpha=64,
                lora_dropout=0.05,
                bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            model = get_peft_model(base_model, lora_config)
            model.print_trainable_parameters()
    # -------------------------------------------------------------------
    # GRPO stage - this is where the reward "feedback" comes in
    # -------------------------------------------------------------------
    if args.smoke_test:
        training_args = GRPOConfig(
            output_dir=os.path.join(OUTPUT_DIR, "smoke_test"),
            learning_rate=2e-5,
            max_steps=10,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            gradient_accumulation_steps=1,
            num_generations=4,
            max_completion_length=256,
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
            temperature=1.8,
            beta=0.3,
        )
    else:
        training_args = GRPOConfig(
            output_dir=OUTPUT_DIR,
            learning_rate=2e-5,
            num_train_epochs=3,
            per_device_train_batch_size=1,        # Changed from 4
            per_device_eval_batch_size=2,         # Changed from 8
            gradient_accumulation_steps=16,       # Changed from 4
            num_generations=2,                    # Changed from 8
            optim="paged_adamw_8bit",             # Added 8-bit optimizer
            max_completion_length=256,
            bf16=True,
            fp16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            remove_unused_columns=False,
            logging_steps=10,
            save_strategy="steps",
            save_steps=200,
            eval_strategy="steps",
            eval_steps=200,
            save_total_limit=3,
            report_to="none",
            seed=SEED,
            temperature=1.8,
            beta=0.3,
        )

    print("Creating GRPO trainer...")
    canary_examples = [eval_dataset[i] for i in range(min(5, len(eval_dataset)))]
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[mmlu_format_reward, mmlu_accuracy_reward],
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        callbacks=[CanaryCallback(
            model, tokenizer, canary_examples,
            every_n_steps=(2 if args.smoke_test else args.canary_every),
        )],
    )

    resume_path = args.resume_from_checkpoint
    if resume_path == "auto":
        resume_path = find_latest_checkpoint(OUTPUT_DIR)
        print("Auto-resume: found checkpoint ->", resume_path)

    print("\n=== STARTING GRPO TRAINING (WITH FEEDBACK) ===")
    if resume_path:
        train_result = trainer.train(resume_from_checkpoint=resume_path)
    else:
        train_result = trainer.train()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.smoke_test:
        print("\n*** SMOKE TEST COMPLETE. Nothing was saved to FINAL_MODEL_DIR. ***")
        print("Check the canary logs above: if generations show <think>/<answer> tags")
        print("and non-zero rewards, the pipeline is healthy - run the real thing:")
        print("    python train_grpo.py\n")
        return

    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    os.makedirs(FINAL_MODEL_DIR, exist_ok=True)
    trainer.save_model(FINAL_MODEL_DIR)
    tokenizer.save_pretrained(FINAL_MODEL_DIR)
    print("Final model saved to:", FINAL_MODEL_DIR)

    run_final_evaluation(model, tokenizer, eval_dataset)


if __name__ == "__main__":
    main()