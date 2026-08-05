"""Load base GPT-2 + the fine-tuned LoRA adapter and compare output.

Run after train.py. Shows base vs fine-tuned answers side by side so the
style shift is obvious. If no adapter exists yet, it only runs the base.
"""

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import PeftModel
    _HAS_PEFT = True
except ImportError:
    _HAS_PEFT = False

BASE_MODEL = "gpt2"
ADAPTER_DIR = Path(__file__).parent / "models" / "adapter"

TEST_PROMPTS = [
    "Q: What is a semaphore?\nA:",
    "Q: What is a webhook?\nA:",
    "Q: What is idempotency?\nA:",
]


def load_base():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    model.eval()
    return model, tokenizer


def attach_adapter(model):
    if not _HAS_PEFT or not ADAPTER_DIR.exists():
        return None
    tuned = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
    tuned.eval()
    return tuned


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 40) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return text[len(prompt):].strip()


def main() -> None:
    base, tokenizer = load_base()
    tuned = attach_adapter(base)

    if tuned is None:
        print("No adapter found — showing BASE GPT-2 only. Run train.py first.\n")

    for prompt in TEST_PROMPTS:
        q = prompt.replace("\n", " ").strip()
        print("=" * 60)
        print(q)
        print("-" * 60)
        # Reload a clean base for the "before" (PEFT wraps in place).
        fresh_base, _ = load_base()
        print("BASE:   ", generate(fresh_base, tokenizer, prompt))
        if tuned is not None:
            print("TUNED:  ", generate(tuned, tokenizer, prompt))
        print()


if __name__ == "__main__":
    main()