"""
Shared configuration for baseline evaluation and GRPO training.
Edit values here once — both scripts import from this file.
"""
import os

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"  
DATASET_ID = "sarvamai/mmlu-indic"
DATASET_CONFIG = "hi"

# Your main directory — change this to wherever you want checkpoints/results saved
BASE_DIR = "root_directory_path"

# Sub-folder for this run — bump the date/tag when you want a fresh run
RUN_TAG = "checkpoints"
OUTPUT_DIR = os.path.join(BASE_DIR, RUN_TAG)
FINAL_MODEL_DIR = os.path.join(OUTPUT_DIR, "final_model")
SFT_WARMSTART_DIR = os.path.join(OUTPUT_DIR, "sft_warmstart")

SEED = 42

# How many samples to use for the quick baseline ("without feedback") eval
BASELINE_EVAL_SIZE = 100

# How many samples (out of the ~14k available) to use for GRPO train+eval
GRPO_SUBSET_SIZE = 1000
GRPO_TEST_SPLIT = 0.2  # 20% of the subset -> eval, rest -> train

MAX_SFT_LEN = 512

SYSTEM_PROMPT = (
    "निम्नलिखित बहुविकल्पीय प्रश्न का उत्तर दें। "
    "आपको पहले <think> टैग के अंदर अपना तर्क लिखना होगा, "
    "और फिर <answer> टैग के अंदर अपना अंतिम विकल्प (A, B, C, या D) लिखना होगा।\n\n"
    "स्वरूपण का उदाहरण:\n"
    "<think>\n"
    "यहाँ अपना तर्क लिखें...\n"
    "</think>\n"
    "<answer>A</answer>\n"
    "---"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)