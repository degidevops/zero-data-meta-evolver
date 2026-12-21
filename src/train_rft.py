"""RFT (Rejection sampling Fine-Tuning): LoRA SFT pada solusi terverifikasi.

Setiap ronde melatih adapter LoRA BARU dari base model pada dataset
AKUMULASI (semua solusi terverifikasi dari ronde-ronde sebelumnya, di-cap dan
seimbang antar keluarga) — lebih stabil daripada menumpuk adapter, dan
collapse terdeteksi lewat gerbang eval held-out di run_round.py.

Label masking: token prompt di-loss dengan -100; model hanya belajar
men-generate solusi (bagian assistant).
"""
from __future__ import annotations

import hashlib
import os
import shutil

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

from src.model_io import chat_prompt, resolve_dtype, from_pretrained_causal

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]


def _ta_known_params():
    """Nama parameter yang dikenal TrainingArguments versi terpasang.

    Return None bila kelas menerima **kwargs (tak bisa difilter). transformers
    v5 menghapus beberapa argumen (mis. warmup_ratio -> warmup_steps float);
    helper ini membuat train_rft adaptif lintas versi tanpa crash.
    """
    import inspect
    params = inspect.signature(TrainingArguments).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return {
        n for n, p in params.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                      inspect.Parameter.KEYWORD_ONLY)
    }


class SFTDataset(Dataset):
    """Contoh = {"prompt": str, "solution": str}; sudah dipra-tokenisasi."""

    def __init__(self, examples, tok, max_seq_len=1024):
        self.data = []
        self.skipped = 0
        eos = tok.eos_token or ""
        for ex in examples:
            p_ids = tok(chat_prompt(tok, ex["prompt"]),
                        add_special_tokens=False)["input_ids"]
            r_ids = tok(ex["solution"].strip() + eos,
                        add_special_tokens=False)["input_ids"]
            ids = p_ids + r_ids
            if not r_ids or len(ids) > max_seq_len:
                self.skipped += 1
                continue
            self.data.append({
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "labels": [-100] * len(p_ids) + r_ids,  # prompt tidak dilatih
            })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


def make_collator(pad_id):
    """Padding kanan (mode training); labels dipad dengan -100."""

    def collate(features):
        max_len = max(len(f["input_ids"]) for f in features)
        ii, am, lb = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            ii.append(f["input_ids"] + [pad_id] * pad)
            am.append(f["attention_mask"] + [0] * pad)
            lb.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(ii, dtype=torch.long),
            "attention_mask": torch.tensor(am, dtype=torch.long),
            "labels": torch.tensor(lb, dtype=torch.long),
        }

    return collate


def train_rft(model_id, examples, cfg, out_dir, log=print):
    """Latih adapter LoRA baru dari base model; simpan ke out_dir.

    cfg["train"] kunci yang dipakai: lr, epochs, max_steps (override),
    per_device_train_batch_size, gradient_accumulation_steps, max_seq_len,
    lora_r, lora_alpha, lora_dropout, logging_steps.
    Return dict statistik training.
    """
    tc = cfg.get("train", {})
    dtype = resolve_dtype(cfg.get("dtype", "auto"))
    seed = cfg.get("seed", 42)
    torch.manual_seed(seed)

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = from_pretrained_causal(model_id, dtype)
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    lora = LoraConfig(
        r=tc.get("lora_r", 16),
        lora_alpha=tc.get("lora_alpha", 32),
        lora_dropout=tc.get("lora_dropout", 0.05),
        target_modules=TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)

    ds = SFTDataset(examples, tok, tc.get("max_seq_len", 1024))
    log(f"  dataset RFT: {len(ds)} contoh"
        + (f" ({ds.skipped} dilewati, terlalu panjang)" if ds.skipped else ""))
    if len(ds) == 0:
        raise RuntimeError("Dataset kosong setelah filter panjang — periksa solusi.")

    known = _ta_known_params()
    targs = dict(
        output_dir=os.path.join(out_dir, "_tmp"),
        learning_rate=tc.get("lr", 2e-4),
        per_device_train_batch_size=tc.get("per_device_train_batch_size", 4),
        gradient_accumulation_steps=tc.get("gradient_accumulation_steps", 4),
        logging_steps=tc.get("logging_steps", 5),
        save_strategy="no",
        report_to="none",
        seed=seed,
    )
    # warmup: v4 pakai warmup_ratio; v5 menghapusnya -> warmup_steps (float = rasio 0-1)
    if known is None or "warmup_ratio" in known:
        targs["warmup_ratio"] = 0.05
    else:
        targs["warmup_steps"] = 0.05
    if tc.get("max_steps"):
        targs["max_steps"] = tc["max_steps"]
    else:
        targs["num_train_epochs"] = tc.get("epochs", 2)
    if dtype == torch.float16:
        targs["fp16"] = True
    elif dtype == torch.bfloat16:
        targs["bf16"] = True
    if known is not None:
        for k in [k for k in targs if k not in known]:
            log(f"  [train_rft] TrainingArguments v terpasang tak mengenal '{k}' — dilewati")
            targs.pop(k)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(**targs),
        train_dataset=ds,
        data_collator=make_collator(tok.pad_token_id),
    )
    trainer.train()

    # A3: simpan atomik — tulis ke .partial lalu rename; direktori adapter tidak
    # pernah terlihat setengah jadi oleh detect_start_round/backup (crash di
    # tengah save_pretrained dulu menyisakan direktori parsial yang tertangkap
    # resume/backup sebagai adapter utuh).
    partial = out_dir + ".partial"
    if os.path.isdir(partial):
        shutil.rmtree(partial)
    model.save_pretrained(partial)  # hanya adapter (peft)
    old = out_dir + ".old"
    if os.path.isdir(old):
        shutil.rmtree(old)
    if os.path.isdir(out_dir):
        os.rename(out_dir, old)
    os.rename(partial, out_dir)
    if os.path.isdir(old):
        shutil.rmtree(old, ignore_errors=True)

    loss = None
    history = getattr(getattr(trainer, "state", None), "log_history", None) or []
    for entry in reversed(history):
        if "loss" in entry:
            loss = round(float(entry["loss"]), 4)
            break

    adapter_file = os.path.join(out_dir, "adapter_model.safetensors")
    sha = None
    if os.path.exists(adapter_file):
        h = hashlib.sha256()
        with open(adapter_file, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()[:16]

    return {
        "train_loss": loss,
        "n_examples": len(ds),
        "skipped_long": ds.skipped,
        "adapter_dir": out_dir,
        "adapter_sha256_16": sha,
        "dtype": str(dtype),
    }
