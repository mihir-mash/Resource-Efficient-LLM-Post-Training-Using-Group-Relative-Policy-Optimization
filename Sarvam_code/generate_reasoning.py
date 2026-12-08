"""
generate_reasoning.py
Since DAMINI only ships (comment, label) pairs, this script creates the
missing supervision signal: a concise, category-specific Chain-of-Thought
rationale for every TRAIN example, so the fine-tuned model learns to
*reason* to the label rather than pattern-match to it.

Two generation modes:
  1. TEACHER (default if ANTHROPIC_API_KEY is set): calls a strong LLM,
     conditioned on the GOLD label + the paper's own category definition,
     to write a short rationale. This is standard label-conditioned
     rationale distillation -- the teacher explains a label it is given,
     it does not re-decide the label itself, so silver labels are
     preserved exactly.
  2. FALLBACK (offline / no API key / grading): a deterministic
     template-based generator built from the same category definitions,
     so the whole pipeline runs end-to-end without any external API.

Usage:
    python generate_reasoning.py --mode teacher   # requires ANTHROPIC_API_KEY
    python generate_reasoning.py --mode template   # no key needed
    python generate_reasoning.py                   # auto: teacher if key present else template
"""

import argparse
import os
import time
from pathlib import Path
from typing import Dict

import pandas as pd
from tqdm import tqdm

import config
import utils
from prompts import LABEL_DEFINITIONS


# ----------------------------------------------------------------------
# Mode 1: Teacher LLM (Anthropic API)
# ----------------------------------------------------------------------
TEACHER_SYSTEM = (
    "You are annotating training data for a Hindi misogyny-detection classifier. "
    "You will be given a Hindi comment and its GOLD category label. Write a SHORT "
    "(1-3 sentence), concise, category-specific rationale explaining why this "
    "comment fits that exact category, referring to the specific words/implications "
    "in the comment. Do not question or change the given label. Do not add a header "
    "or restate the label. Output ONLY the rationale text, in English."
)


def _teacher_prompt(comment: str, label: str) -> str:
    definition = LABEL_DEFINITIONS.get(label, "")
    return (
        f"Comment (Hindi): \"{comment}\"\n"
        f"Gold category: {label}\n"
        f"Category definition: {definition}\n\n"
        "Write the rationale now."
    )


def generate_reasoning_teacher(comment: str, label: str, client, retries: int = 3) -> str:
    prompt = _teacher_prompt(comment, label)
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model=config.TEACHER_MODEL,
                max_tokens=config.TEACHER_MAX_TOKENS,
                temperature=config.TEACHER_TEMPERATURE,
                system=TEACHER_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(
                block.text for block in resp.content if getattr(block, "type", None) == "text"
            ).strip()
            if text:
                return text
        except Exception as e:
            wait = 2 ** attempt
            print(f"[teacher] error ({e}), retrying in {wait}s...")
            time.sleep(wait)
    # last-resort fallback for this single row
    return generate_reasoning_template(comment, label)


# ----------------------------------------------------------------------
# Mode 2: Deterministic template fallback (no API needed)
# ----------------------------------------------------------------------
TEMPLATE_BY_LABEL = {
    "Stereotype": (
        "The comment reduces the woman/women to a rigid, oversimplified role or "
        "trait rather than treating them as individuals, echoing the pattern of "
        "{definition}"
    ),
    "Sexual Harassment": (
        "The comment makes an unsolicited, inappropriate reference to the woman's "
        "body or sexuality intended to objectify or demean her, matching the "
        "definition: {definition}"
    ),
    "Intimidate": (
        "The comment uses language meant to instill fear or dominate the woman "
        "through threat or aggression, consistent with: {definition}"
    ),
    "Disparage": (
        "The comment belittles the woman with a derogatory, condescending remark "
        "about her attributes or worth, matching: {definition}"
    ),
    "Toxicity-Hostility": (
        "The comment is aggressive or controlling toward the woman, imposing "
        "restrictions or hostility on her autonomy, consistent with: {definition}"
    ),
    "Coercion": (
        "The comment pressures the woman to give up her rights, career, or "
        "independence in favor of familial/societal expectations, matching: "
        "{definition}"
    ),
    "Non-Misogynistic": (
        "The comment contains no misogynistic content -- it is either neutral or "
        "expresses supportive/respectful sentiment, consistent with: {definition}"
    ),
}


def generate_reasoning_template(comment: str, label: str) -> str:
    definition = LABEL_DEFINITIONS.get(label, "no misogyny is present.")
    # lower-case the first letter of the definition for a smoother sentence
    definition = definition[0].lower() + definition[1:] if definition else definition
    template = TEMPLATE_BY_LABEL.get(label, "{definition}")
    return template.format(definition=definition)


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------
def run(mode: str = "auto", limit: int = None):
    train_df = pd.read_csv(config.TRAIN_SPLIT_PATH)
    if limit:
        train_df = train_df.head(limit)

    if mode == "auto":
        mode = "teacher" if config.USE_TEACHER_API else "template"
    print(f"[generate_reasoning] mode = {mode} | n = {len(train_df)}")

    client = None
    if mode == "teacher":
        try:
            import anthropic
        except ImportError:
            raise RuntimeError(
                "pip install anthropic to use --mode teacher, or use --mode template."
            )
        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    records = []
    for _, row in tqdm(train_df.iterrows(), total=len(train_df)):
        comment, label = row["comment"], row["label"]
        if mode == "teacher":
            reasoning = generate_reasoning_teacher(comment, label, client)
        else:
            reasoning = generate_reasoning_template(comment, label)
        records.append({"comment": comment, "label": label, "reasoning": reasoning})

    utils.save_jsonl(records, config.TRAIN_REASONING_PATH)
    print(f"Saved {len(records)} reasoning-annotated examples -> {config.TRAIN_REASONING_PATH}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["auto", "teacher", "template"], default="auto")
    parser.add_argument("--limit", type=int, default=None, help="debug: only process first N rows")
    args = parser.parse_args()
    run(mode=args.mode, limit=args.limit)