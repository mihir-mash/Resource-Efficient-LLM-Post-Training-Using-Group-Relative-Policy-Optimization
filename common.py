"""
Shared utilities used by both baseline_eval.py (no feedback / no training)
and train_grpo.py (with feedback / GRPO training).

Keeping this logic in one place means the prompt format, answer parsing,
and reward functions are IDENTICAL between baseline and trained runs, so
the accuracy numbers are actually comparable.
"""
import os
import re
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import MODEL_ID, SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Model / tokenizer loading
# ---------------------------------------------------------------------------

def load_tokenizer():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, fix_mistral_regex=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    print("Tokenizer loaded | pad:", tokenizer.pad_token, "| eos:", tokenizer.eos_token)

    if getattr(tokenizer, "chat_template", None):
        print("Chat template found on tokenizer - prompts use tokenizer.apply_chat_template().")
    else:
        print(
            "\n*** WARNING: no chat_template found on this tokenizer. ***\n"
            "build_baseline_prompt/build_grpo_prompt call tokenizer.apply_chat_template(),\n"
            "which will fail or behave unpredictably without a template. If you see errors\n"
            "here, switch those functions back to raw f-string prompts for this model.\n"
        )

    return tokenizer


def load_base_model_4bit(device_map=None, use_cache=False):
    """
    device_map=None (default): auto-detect.
      - If running under `accelerate launch` / `torchrun` (multi-GPU DDP),
        each process loads its OWN full copy of the model on its OWN GPU
        (device_map={"": local_process_index}). This is data parallelism.
      - If running as a single plain `python ...` process,
        falls back to device_map="auto", which is model-parallel (splits
        the model's layers across GPUs).

    use_cache: MUST be True for clean generation/inference (baseline eval,
        final eval, canary checks). MUST be False during actual training
        with gradient checkpointing (the two are incompatible and PEFT/TRL
        expect this to be off while training). Getting this backwards is a
        confirmed cause of garbled, input-independent generation output —
        do not silently default this for both use cases.
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    if device_map is None:
        local_rank = os.environ.get("LOCAL_RANK")
        if local_rank is not None:
            device_map = {"": int(local_rank)}
            print(f"Distributed run detected (LOCAL_RANK={local_rank}). "
                  f"Loading full model copy on cuda:{local_rank} (data parallel).")
        else:
            device_map = {"": 0}
            print("Single-process run. Using device_map='auto' "
                  "(splits model across GPUs - use `accelerate launch` instead "
                  "for real multi-GPU speedup).")

    print("Loading model in 4-bit NF4...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = use_cache
    print(f"model.config.use_cache set to: {use_cache}")

    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
        model.generation_config.use_cache = use_cache

    print("Model loaded | device:", model.device)
    return model


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------

def build_question_block(item):
    return (
        f"प्रश्न: {item['question']}\n"
        f"A) {item['choices'][0]}\n"
        f"B) {item['choices'][1]}\n"
        f"C) {item['choices'][2]}\n"
        f"D) {item['choices'][3]}"
    )


def build_baseline_prompt(item, tokenizer):
    """Plain instruction, no <think>/<answer> format spec — used for the
    'without feedback' baseline so it reflects true zero-shot behavior."""
    messages = [{"role": "user", "content": f"{build_question_block(item)}\nउत्तर केवल A, B, C, या D में दें:"}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def build_grpo_prompt(item, tokenizer):
    """Prompt with the think/answer format instructions — used for
    GRPO training/eval and for the final post-training evaluation."""
    messages = [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{build_question_block(item)}\nउत्तर:"}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def format_mmlu(example, tokenizer):
    """Dataset .map() function: turns a raw MMLU row into {prompt, solution}."""
    expected_letter = chr(65 + int(example["answer"]))
    return {
        "prompt": build_grpo_prompt(example, tokenizer),
        "solution": expected_letter,
    }


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

_HINDI_LETTER_MAP = {"ए": "A", "बी": "B", "सी": "C", "डी": "D"}


def extract_final_answer(text):
    match = re.search(r"<\s*answer\s*>\s*([A-D])\s*<\s*/\s*answer\s*>", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    snippet = text[:60].upper()
    for hi, eng in _HINDI_LETTER_MAP.items():
        snippet = snippet.replace(hi, eng)
    match = re.search(r"\b([A-D])\b", snippet)
    if match:
        return match.group(1)
    return None


# ---------------------------------------------------------------------------
# GRPO reward functions ("the feedback")
# ---------------------------------------------------------------------------

def mmlu_format_reward(completions, **kwargs):
    rewards = []
    for completion in completions:
        content = completion[0].get("content", "") if isinstance(completion, list) else str(completion)
        reward = 0.0
        if re.search(r"<\s*think\s*>.*?<\s*/\s*think\s*>", content, re.DOTALL):
            reward += 0.1
        if re.search(r"<\s*answer\s*>\s*([A-D])\s*<\s*/\s*answer\s*>", content, re.IGNORECASE):
            reward += 0.1
        rewards.append(reward)
    return rewards


def mmlu_accuracy_reward(completions, solution, **kwargs):
    rewards = []
    for completion, gold_solution in zip(completions, solution):
        if isinstance(completion, list):
            content = completion[0].get("content", "") if (len(completion) > 0 and isinstance(completion[0], dict)) else str(completion)
        else:
            content = str(completion)

        answer_match = re.search(r"<\s*answer\s*>\s*([A-D])\s*<\s*/\s*answer\s*>", content, re.IGNORECASE)
        if answer_match:
            predicted_letter = answer_match.group(1).strip().upper()
            gold_letter = str(gold_solution).strip().upper()
            reward = 1.0 if predicted_letter == gold_letter else 0.0
        else:
            reward = 0.0
        rewards.append(reward)
    return rewards


# ---------------------------------------------------------------------------
# Shared evaluation loop (used for baseline, and for final post-training eval)
# ---------------------------------------------------------------------------

def run_evaluation(model, tokenizer, dataset, prompt_fn, max_new_tokens=256, log_every=1):
    """
    IMPORTANT: model.config.use_cache must be True before calling this, or
    generation will be silently broken (confirmed failure mode: garbled,
    input-independent output). This function does NOT flip it for you,
    because it's also used mid-training in some flows where the caller
    needs to control that explicitly. Callers must set it themselves.
    """
    if not getattr(model.config, "use_cache", None):
        print(
            "\n*** WARNING: model.config.use_cache is False (or unset) going into "
            "run_evaluation(). Generation output will likely be garbled. Set "
            "model.config.use_cache = True before calling this for inference. ***\n"
        )

    model.eval()
    correct = 0
    total = 0
    no_answer = 0
    results = []

    for idx, item in enumerate(dataset):
        expected_letter = chr(65 + int(item["answer"])) if "answer" in item else str(item["solution"]).upper()
        prompt = prompt_fn(item)

        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated_tokens = outputs[0, inputs["input_ids"].shape[1]:]
        generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        predicted_letter = extract_final_answer(generated_text)
        is_correct = predicted_letter == expected_letter

        if is_correct:
            correct += 1
        if predicted_letter is None:
            no_answer += 1
        total += 1

        results.append({
            "index": idx,
            "expected": expected_letter,
            "predicted": predicted_letter,
            "generated": generated_text,
            "correct": is_correct,
        })

        if (idx + 1) % log_every == 0:
            print(
                f"[{idx + 1}/{len(dataset)}] "
                f"Expected={expected_letter} Predicted={predicted_letter} "
                f"Correct={is_correct} | Raw: {generated_text[:60]!r}"
            )

    accuracy = 100 * correct / total if total else 0.0
    return accuracy, correct, total, no_answer, results


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print("Saved:", path)


# ---------------------------------------------------------------------------
# Canary logging
# ---------------------------------------------------------------------------

def log_canary_generations(model, tokenizer, canary_examples, tag="", max_new_tokens=128, n=3):
    """
    Temporarily flips model.config.use_cache to True for generation, then
    restores whatever it was before (so this is safe to call mid-training,
    where use_cache is deliberately False for the training step itself).
    """
    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", False)
    model.config.use_cache = True
    model.eval()

    print(f"\n--- CANARY CHECK {('[' + tag + ']') if tag else ''} ---")
    n_ok_format = 0
    for i, item in enumerate(canary_examples[:n]):
        prompt = build_grpo_prompt(item, tokenizer)
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        gen_tokens = outputs[0, inputs["input_ids"].shape[1]:]
        gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        has_format = bool(re.search(r"<\s*think\s*>.*?<\s*/\s*think\s*>.*?<\s*answer\s*>\s*([A-D])\s*<\s*/\s*answer\s*>", gen_text, re.DOTALL | re.IGNORECASE))
        predicted = extract_final_answer(gen_text)
        if has_format:
            n_ok_format += 1

        print(f"  [{i}] format_ok={has_format} predicted={predicted} | {gen_text[:120]!r}")

    print(f"--- {n_ok_format}/{min(n, len(canary_examples))} canaries used correct format ---\n")

    model.config.use_cache = prev_use_cache
    if was_training:
        model.train()

    return n_ok_format