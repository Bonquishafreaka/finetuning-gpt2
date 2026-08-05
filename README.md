# finetuning-gpt2

A minimal, hands-on fine-tuning project: teach GPT-2 a **terse technical
answer style** using a small LoRA adapter. Fully local, open-source model,
no API key, no account.

This repo is intentionally scoped to *just fine-tuning*. A separate repo
(`agent-rag-llamaindex`) will handle RAG and agents later, with a stronger
model — GPT-2 can't do tool-calling, so it doesn't belong there.

## What you'll learn
- How LoRA fine-tuning works (freeze the base, train a tiny adapter)
- The full loop: format data → train → save adapter → load → compare output

## Setup

pip install -r requirements.txt

(In GitHub Codespaces, run this in the terminal. CPU is fine for GPT-2.)

## 1. Train

python train.py

Produces a LoRA adapter in `models/adapter/` (a few MB, gitignored).

## 2. Compare base vs fine-tuned

python generate.py

Prints base GPT-2 answers next to fine-tuned ones so the style shift is
visible.

## Notes
- **GPT-2 is a weak 2019 base model**, chosen because it's fully open and the
  fine-tuning effect is very visible. Output is rough by design — the point is
  seeing *behavior change*, not production quality.
- **Each training run produces one adapter.** Run again with different data
  and you get a separate adapter; the base model never changes.
- Fine-tuning teaches *style/behavior*, not *facts*. For facts, you want RAG
  (that's the next repo).
- To try a stronger base, change `BASE_MODEL` in `train.py` — but chat models
  like Qwen use a different data format, so keep GPT-2 for this first run.

## Structure

finetuning-gpt2/
├── data.jsonl # training examples (prompt/completion pairs)
├── train.py # LoRA fine-tune script
├── generate.py # load adapter, compare base vs tuned
├── requirements.txt
├── .gitignore
└── models/ # adapter output (created by train.py, gitignored)