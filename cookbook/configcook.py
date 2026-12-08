"""
Config for the cookbook-aligned GRPO run.
Reference: https://huggingface.co/learn/cookbook/en/fine_tuning_llm_grpo_trl

This intentionally mirrors the cookbook's structure: straight GRPO post-training,
no separate SFT warm-start stage, conversational (list-of-messages) prompts.
"""
import os

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DATASET_ID = "sarvamai/mmlu-indic"   # keep if you still want Hindi MMLU
DATASET_CONFIG = "hi"  

BASE_DIR = "root_directory_path"
RUN_TAG = "cookbook_run"          # separate folder, doesn't touch your old runs
OUTPUT_DIR = os.path.join(BASE_DIR, RUN_TAG)
FINAL_MODEL_DIR = os.path.join(OUTPUT_DIR, "final_model")

SEED = 42

# How many samples (out of the ~14k available) to use for GRPO train+eval
GRPO_SUBSET_SIZE = 1000
GRPO_TEST_SPLIT = 0.2  # 20% of the subset -> eval, rest -> train

MAX_PROMPT_LENGTH = 512
MAX_COMPLETION_LENGTH = 128

# Exact system prompt used in the DeepSeek-R1 / HF cookbook GRPO recipe
SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. "
    "The assistant first thinks about the reasoning process in the mind and then provides the user "
    "with the answer. The reasoning process and answer are enclosed within <think> </think> and "
    "<answer> </answer> tags, respectively, i.e., <think> reasoning process here </think>"
    "<answer> answer here </answer>"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)