"""Write finetune/qlora_announcement_reader.ipynb (Kaggle notebook) from the cells below.

  py finetune/make_notebook.py

The scoring code is copied from reader.py so the notebook and the local evaluation use the same metric.
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reader  # noqa: E402

HERE = Path(__file__).resolve().parent

MD_INTRO = """# QLoRA fine-tune: discount-announcement reader (Chegirma Detektor)

Teaches a small open model to turn a shop's discount post (Uzbek / Russian) + its post date into a **fixed JSON**:
`product, old_price, new_price, discount_pct, discount_upto, discount_amount, currency, start_date, end_date`.
The model only **reads** announcements; it never decides whether a discount is legal (that is the deterministic
rule + the inspector).

**Data** (from `finetune/build_dataset.py`): `train.jsonl` 2,400 + `val.jsonl` 240 **synthetic** posts with exact
labels (styles and traps of real posts: lists, "N% gacha", sale-only prices, nasiya installments, cashback, gifts,
promo codes, relative dates, $ prices); `test.jsonl` = **30 real hand-labelled posts, never trained on**.

**Kaggle setup**
1. *Add Data* → upload the folder `finetune/data` as a dataset (any name; the notebook finds `train.jsonl`).
2. *Settings* → Accelerator **GPU T4 x2** (or P100), **Internet on** (to install packages and download the model).
3. *Run all*. Training takes roughly 40–80 min on a T4 for 1 epoch (set `EPOCHS` below).

Outputs in `/kaggle/working/`: `before_after.csv`, `loss_curves.png`, `predictions_test.jsonl`,
`announcement-reader-lora/` (adapter) and `announcement-reader-lora.zip`."""

CELL_INSTALL = """%pip install -q -U "transformers>=4.51" "peft>=0.14" "trl>=0.20" "bitsandbytes>=0.45" accelerate datasets"""

CELL_CONFIG = """import glob, json, os, re, time
import torch

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"     # fallback if unavailable: "Qwen/Qwen2.5-3B-Instruct"
EPOCHS = 1
LR = 2e-4
MAX_LEN = 1024
EVAL_VAL_N = 120                             # synthetic val examples scored before/after (all 30 real test posts too)

found = glob.glob("/kaggle/input/**/train.jsonl", recursive=True) or glob.glob("finetune/data/train.jsonl")
assert found, "Add the dataset with train.jsonl / val.jsonl / test.jsonl (folder finetune/data)"
DATA_DIR = os.path.dirname(found[0])
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "out"
os.makedirs(OUT, exist_ok=True)
BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
DTYPE = torch.bfloat16 if BF16 else torch.float16
print("data:", DATA_DIR, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", "| bf16:", BF16)

def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

train, val, test = (load_jsonl(f"{DATA_DIR}/{n}.jsonl") for n in ("train", "val", "test"))
print(len(train), "train |", len(val), "val |", len(test), "test (real)")"""

CELL_SCORER_HEAD = "# same metric as reader.py in the project\nimport re\n"

CELL_MODEL = """from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=DTYPE)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto", torch_dtype=DTYPE)
model.config.use_cache = True
print(f"{MODEL_ID}: {model.num_parameters() / 1e9:.2f}B parameters (4-bit)")"""

CELL_GENERATE = """def parse_json(text):
    m = re.search(r"\\{.*\\}", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}

@torch.no_grad()
def predict(rows, batch=8, max_new_tokens=200):
    model.eval()
    out = []
    for i in range(0, len(rows), batch):
        prompts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False) for r in rows[i:i + batch]]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        out += [parse_json(t) for t in texts]
    return out

def gold(rows):
    return [json.loads(r["messages"][2]["content"]) for r in rows]

def evaluate(tag):
    t0 = time.time()
    res = {f"{tag}: real test (30)": score(p_test := predict(test), gold(test)),
           f"{tag}: synthetic val ({EVAL_VAL_N})": score(predict(val[:EVAL_VAL_N]), gold(val[:EVAL_VAL_N]))}
    print(f"{tag} evaluated in {time.time() - t0:.0f}s")
    return res, p_test"""

CELL_BEFORE = """import pandas as pd
before, p_before = evaluate("before (base model, zero-shot)")
pd.DataFrame(before)"""

CELL_TRAIN = """from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

def to_pc(rows):   # prompt/completion format: loss only on the JSON answer
    return Dataset.from_list([{"prompt": r["messages"][:2], "completion": r["messages"][2:]} for r in rows])

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
cfg = SFTConfig(output_dir=f"{OUT}/checkpoints", num_train_epochs=EPOCHS, learning_rate=LR,
                per_device_train_batch_size=4, per_device_eval_batch_size=4, gradient_accumulation_steps=4,
                lr_scheduler_type="cosine", warmup_ratio=0.05, logging_steps=10, eval_strategy="steps",
                eval_steps=50, save_strategy="no", bf16=BF16, fp16=not BF16, gradient_checkpointing=True,
                max_length=MAX_LEN, report_to="none", seed=42)
model.config.use_cache = False
trainer = SFTTrainer(model=model, args=cfg, train_dataset=to_pc(train), eval_dataset=to_pc(val[:EVAL_VAL_N]),
                     processing_class=tok, peft_config=lora)
trainer.model.print_trainable_parameters()
trainer.train()
model = trainer.model
model.config.use_cache = True"""

CELL_CURVES = """import matplotlib.pyplot as plt
h = pd.DataFrame(trainer.state.log_history)
tr, ev = h.dropna(subset=["loss"]), h.dropna(subset=["eval_loss"])
plt.figure(figsize=(7, 4))
plt.plot(tr.step, tr.loss, label="train loss")
plt.plot(ev.step, ev.eval_loss, "o-", label="val loss")
plt.xlabel("step"); plt.ylabel("loss"); plt.title("QLoRA training (announcement reader)"); plt.legend(); plt.grid(alpha=.3)
plt.savefig(f"{OUT}/loss_curves.png", dpi=120, bbox_inches="tight"); plt.show()
h.to_csv(f"{OUT}/training_log.csv", index=False)"""

CELL_AFTER = """after, p_after = evaluate("after (QLoRA)")
table = pd.DataFrame({**before, **after})
table["rules reader (local baseline)"] = pd.Series(RULES_BASELINE)
table.to_csv(f"{OUT}/before_after.csv")
with open(f"{OUT}/predictions_test.jsonl", "w", encoding="utf-8") as f:
    for r, b, a in zip(test, p_before, p_after):
        f.write(json.dumps({"input": r["messages"][1]["content"][:300], "gold": json.loads(r["messages"][2]["content"]),
                            "before": b, "after": a}, ensure_ascii=False) + "\\n")
table"""

CELL_SAVE = """import shutil
model.save_pretrained(f"{OUT}/announcement-reader-lora")
tok.save_pretrained(f"{OUT}/announcement-reader-lora")
shutil.make_archive(f"{OUT}/announcement-reader-lora", "zip", f"{OUT}/announcement-reader-lora")
print("saved adapter:", f"{OUT}/announcement-reader-lora.zip")"""

MD_END = """## Reading the results
- **real test (30)** is the number that matters: real posts the model never saw. Synthetic val shows the model
  learned the format; a big gap between val and real test means the synthetic styles do not cover real posts yet.
- Compare with the **rules reader** (no model, always available) and with Claude (`py reader.py --llm` locally).
- 30 posts is a small test: one post = 3.3 percentage points. Label more real posts for a firmer number.

## Using the adapter
Download `announcement-reader-lora.zip`. Serve base model + adapter on a GPU machine (e.g. `peft.PeftModel.from_pretrained`
or merge and serve with vLLM) behind the same JSON schema as `reader.py`. The app keeps working without it
(Claude reader or the rules reader)."""


def code(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def main() -> None:
    scorer = CELL_SCORER_HEAD + f"FIELDS = {reader.FIELDS!r}\n\n" + inspect.getsource(reader._tokens) + "\n\n" + \
        inspect.getsource(reader.field_ok) + "\n\n" + inspect.getsource(reader.score)
    base = json.loads((HERE / "rules_baseline.json").read_text(encoding="utf-8")) if (HERE / "rules_baseline.json").exists() else {}
    scorer += f"\n\nRULES_BASELINE = {json.dumps(base)}   # rules reader on the same 30 real posts (py reader.py)\n"
    cells = [md(MD_INTRO), code(CELL_INSTALL),
             md("**After the install cell:** pip may print *dependency conflicts* for bigframes, litellm, cudf, gradio — "
                "Kaggle packages this notebook does not use; ignore them. Then **Run → Restart kernel** and continue "
                "from the next cell (do not re-run the install)."),
             code(CELL_CONFIG), code(scorer), code(CELL_MODEL), code(CELL_GENERATE),
             md("## Before fine-tuning (base model, zero-shot with the same instructions)"), code(CELL_BEFORE),
             md("## QLoRA training (monitored: train / val loss every 10 / 50 steps)"), code(CELL_TRAIN), code(CELL_CURVES),
             md("## After fine-tuning"), code(CELL_AFTER), code(CELL_SAVE), md(MD_END)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    out = HERE / "qlora_announcement_reader.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    for c in cells:                                   # syntax check of every code cell (skip %pip lines)
        if c["cell_type"] == "code":
            compile("".join(x for x in c["source"] if not x.lstrip().startswith("%")), "<cell>", "exec")
    print(f"wrote {out} ({len(cells)} cells, code cells compile)")


if __name__ == "__main__":
    main()
