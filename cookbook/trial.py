import torch
from transformers import AutoTokenizer
from peft import PeftModel
from datasets import load_dataset

from configcook import MODEL_ID, FINAL_MODEL_DIR, DATASET_ID, DATASET_CONFIG, SYSTEM_PROMPT
from commoncook import load_base_model_4bit, build_question_block, extract_final_answer

# ---------------------------------------------------------------------------
# SWITCH: set to False to test the RAW base model (no LoRA adapter)
#         set to True  to test your fine-tuned model
# ---------------------------------------------------------------------------
USE_ADAPTER = True

tokenizer = AutoTokenizer.from_pretrained(
    FINAL_MODEL_DIR if USE_ADAPTER else MODEL_ID,
    trust_remote_code=True,
)

base_model = load_base_model_4bit(use_cache=True)  # use_cache=True for generation

if USE_ADAPTER:
    print(">>> Testing FINE-TUNED model (base + LoRA adapter)")
    model = PeftModel.from_pretrained(base_model, FINAL_MODEL_DIR)
else:
    print(">>> Testing RAW BASE model (no adapter)")
    model = base_model

model.eval()

raw = load_dataset(DATASET_ID, DATASET_CONFIG, split="test").shuffle(seed=0).select(range(10))

correct_count = 0
well_formed_count = 0

for item in raw:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_question_block(item)},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)

    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    expected = chr(65 + int(item["answer"]))
    pred = extract_final_answer(text)
    is_correct = pred == expected
    is_well_formed = "<think>" in text and "<answer>" in text

    correct_count += int(is_correct)
    well_formed_count += int(is_well_formed)

    print("=" * 60)
    print("Expected:", expected, "| Predicted:", pred, "| Correct:", is_correct)
    print("Raw output:", text)

print("\n" + "=" * 60)
print(f"SUMMARY ({'fine-tuned' if USE_ADAPTER else 'base'} model)")
print(f"Accuracy: {correct_count}/10")
print(f"Well-formed (has <think> and <answer>): {well_formed_count}/10")