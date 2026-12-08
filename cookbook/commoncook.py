"""
Utilities aligned with the HF cookbook GRPO recipe.

Key differences from your previous common.py:
- prompt is a LIST of chat messages (system + user), not a pre-rendered string.
  GRPOTrainer applies the chat template internally - we don't call
  tokenizer.apply_chat_template() ourselves here.
- Only two reward functions: format_reward and accuracy_reward, matching
  the cookbook's simple structure (no separate SFT-format-shaping logic).
"""
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from configcook import MODEL_ID, SYSTEM_PROMPT


def load_tokenizer():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, fix_mistral_regex=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("Tokenizer loaded | pad:", tokenizer.pad_token, "| eos:", tokenizer.eos_token)
    return tokenizer


def load_base_model_4bit(use_cache=False):
    from transformers import BitsAndBytesConfig
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print("Loading model in 4-bit NF4 on cuda:0...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = use_cache
    print(f"model.config.use_cache set to: {use_cache}")
    return model
# ---------------------------------------------------------------------------
# Prompt formatting - conversational (list of messages), cookbook style
# ---------------------------------------------------------------------------

def build_question_block(item):
    return (
        f"प्रश्न: {item['question']}\n"
        f"A) {item['choices'][0]}\n"
        f"B) {item['choices'][1]}\n"
        f"C) {item['choices'][2]}\n"
        f"D) {item['choices'][3]}\n"
        f"उत्तर केवल A, B, C, या D में दें:"
    )


def make_conversation(example):
    """
    Cookbook's make_conversation(): returns {"prompt": [...]} as a list of
    chat messages. GRPOTrainer handles the chat template internally - do
    NOT call tokenizer.apply_chat_template() here, that would double up
    with what the trainer already does for conversational datasets.
    """
    expected_letter = chr(65 + int(example["answer"]))
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_question_block(example)},
        ],
        "solution": expected_letter,
    }


# ---------------------------------------------------------------------------
# Reward functions - cookbook style: format_reward + accuracy_reward
# ---------------------------------------------------------------------------

def format_reward(completions, **kwargs):
    """1.0 if the completion has well-formed <think>...</think><answer>...</answer>, else 0.0."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    rewards = []
    for completion in completions:
        content = completion[0]["content"] if isinstance(completion, list) else str(completion)
        rewards.append(1.0 if re.search(pattern, content, re.DOTALL) else 0.0)
    return rewards


def accuracy_reward(completions, solution, **kwargs):
    rewards = []
    for completion, sol in zip(completions, solution):
        content = completion[0]["content"] if isinstance(completion, list) else str(completion)
        # Only award accuracy if answer is inside a properly closed <answer> tag
        # AND a <think> block exists somewhere before it
        has_think = bool(re.search(r"<think>.*?</think>", content, re.DOTALL))
        match = re.search(r"<answer>\s*([A-D])\s*</answer>", content, re.IGNORECASE)
        pred = match.group(1).upper() if match else None
        correct = pred == str(sol).upper()
        rewards.append(1.0 if (correct and has_think) else (0.3 if correct else 0.0))
    return rewards


def extract_final_answer(text):
    match = re.search(r"<answer>\s*([A-D])\s*</answer>", text, re.IGNORECASE)
    return match.group(1).upper() if match else None