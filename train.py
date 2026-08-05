"""Fine-tune GPT-2 with a small LoRA adapter on a terse-answer style.

Runs on CPU (fine for GPT-2 at this size) or GPU if available.
Produces a LoRA adapter in ./models/adapter/.

To try a stronger base later, change BASE_MODEL to e.g.
"Qwen/Qwen2.5-0.5B-Instruct" — but that one is chat-style, so you'd
also switch the data format. GPT-2 keeps this simple for learning.
"""

import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

BASE_MODEL = "gpt2"                       # open source, MIT, no token needed
DATA_PATH = Path(__file__).parent / "data.jsonl"
OUTPUT_DIR = Path(__file__).parent / "models" / "adapter"


def load_dataset() -> Dataset:
    """Read prompt/completion pairs and join them into single text samples.

    GPT-2 is a completion model — it learns to continue text, so we
    concatenate prompt + completion and train on the whole string.
    """
    rows = []
    with open(DATA_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append({"text": obj["prompt"] + obj["completion"]})
    return Dataset.from_list(rows)


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    # GPT-2 has no pad token; reuse EOS so batching works.
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)

    # LoRA: freeze the base model, train only small adapter weights.
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["c_attn"],   # GPT-2's attention projection
    )

    sft_config = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=8,           # small data → more epochs to see effect
        per_device_train_batch_size=4,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",
        # Use fp16 only on GPU; CPU stays in fp32.
        fp16=False,
        use_cpu=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=load_dataset(),
        peft_config=peft_config,
    )

    trainer.train()

    # Save only the adapter (tiny). Base model stays untouched.
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print(f"\nAdapter saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()