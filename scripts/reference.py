"""Write reference outputs from Hugging Face transformers for Dendra's tests.

Usage: nix develop .#reference -c python scripts/reference.py <model dir> <out.json>
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()

prompts = [
    "The capital of France is",
    tok.apply_chat_template(
        [{"role": "user", "content": "Say hello in one short sentence."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ),
]
cases = []
for text in prompts:
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
        top = torch.topk(logits, 5)
        gen = model.generate(ids, max_new_tokens=24, do_sample=False)[0, ids.shape[1]:]
    cases.append({
        "text": text,
        "input_ids": ids[0].tolist(),
        "top5_ids": top.indices.tolist(),
        "top5_logits": top.values.tolist(),
        "greedy_ids": gen.tolist(),
        "greedy_text": tok.decode(gen),
    })
json.dump({"model": model_dir.rstrip("/").split("/")[-1], "cases": cases}, open(out, "w"), indent=1)
print(json.dumps([c["greedy_text"] for c in cases]))
