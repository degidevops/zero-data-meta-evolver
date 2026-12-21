"""Loading model & generasi batch: base Qwen3 + adapter LoRA opsional.

Catatan hardware: JANGAN percaya torch.cuda.is_bf16_supported() untuk memilih
dtype — di T4 (Turing, cc 7.5) fungsi itu True, padahal bf16 di sana hanya
emulasi software: benar tapi ~4x lebih lambat dari fp16 (tanpa tensor core
bf16, tanpa kernel fused attention). Cek compute capability langsung:
cc >= 8 (Ampere+, mis. A100/L4) -> bf16; di bawahnya -> fp16. fp32 CPU.
"""
from __future__ import annotations

import hashlib
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_DTYPE_MAP = {
    "auto": None, "bf16": torch.bfloat16, "fp16": torch.float16,
    "float16": torch.float16, "fp32": torch.float32, "float32": torch.float32,
}


def resolve_dtype(name="auto"):
    """Pilih dtype: 'auto' -> bf16 jika cc>=8 (Ampere+), fp16 jika CUDA lain (T4), fp32 CPU."""
    dt = _DTYPE_MAP.get((name or "auto").lower(), None)
    if dt is not None:
        return dt
    if torch.cuda.is_available():
        # Bukan is_bf16_supported(): True di T4 padahal bf16 cuma emulasi software (~4x lambat).
        if torch.cuda.get_device_capability()[0] >= 8:
            return torch.bfloat16  # Ampere+ (A100/L4): tensor core bf16 native
        return torch.float16  # T4 / Turing / Pascal / Volta
    return torch.float32


def model_tag(model_id, adapter):
    """Tag unik state encoder (audit 2026-12-21 E2/P3): model_id + sha16(adapter).

    Definisi tunggal dipakai run_jepa (fingerprint cache embedding) dan run_round
    (field model_tag di record kandidat) — menegakkan "encoder = adapter
    pembuat" (spec §3.4). Adapter tak ada / safetensors tak utuh -> 'base'."""
    sha = None
    if adapter:
        f = os.path.join(adapter, "adapter_model.safetensors")
        if os.path.exists(f):
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            sha = h.hexdigest()[:16]
    return f"{model_id}|sha={sha or 'base'}"


def chat_prompt(tok, prompt_text, thinking=False):
    """Terapkan chat template Qwen3. Non-thinking mode (kode function pendek)."""
    msgs = [{"role": "user", "content": prompt_text}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=thinking)
    except TypeError:
        # tokenizer lama tanpa parameter enable_thinking
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True)


def from_pretrained_causal(model_id, dt):
    """from_pretrained adaptif versi: v5 pakai 'dtype', <=4.55 pakai 'torch_dtype'."""
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dt)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt)


def _batch_decode(tok, ids, **kw):
    """batch_decode bila ada; v5 menyatukan decode — fallback ke tok.decode."""
    fn = getattr(tok, "batch_decode", None)
    if fn is not None:
        try:
            return fn(ids, **kw)
        except (AttributeError, TypeError, ValueError):
            pass
    return tok.decode(ids, **kw)  # v5: decode(ids batch) -> list[str]


def load_base(model_id, dtype="auto", device=None):
    dt = resolve_dtype(dtype)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = from_pretrained_causal(model_id, dt)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    model.eval()
    return model, tok


def load_with_adapter(model, tok, adapter_path):
    """Bungkus base model dengan adapter LoRA hasil ronde sebelumnya."""
    from peft import PeftModel
    m = PeftModel.from_pretrained(model, adapter_path)
    m.eval()
    return m, tok


@torch.no_grad()
def generate_many(model, tok, prompts, n_samples=1, max_new_tokens=384,
                  temperature=0.9, top_p=0.95, batch_size=8):
    """Generasi batch: tiap prompt diulang n_samples kali (suhu sama -> diversity).

    temperature=None atau <=0 -> greedy (do_sample=False), dipakai untuk pass@1.
    Return: list of list[str], shapes = (len(prompts), n_samples).
    """
    old_side = tok.padding_side
    tok.padding_side = "left"  # wajib untuk generasi batch
    texts = []
    for p in prompts:
        pt = chat_prompt(tok, p)
        texts.extend([pt] * n_samples)

    results = []
    do_sample = temperature is not None and temperature > 0
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
                  pad_token_id=tok.pad_token_id)
        if do_sample:
            kw.update(temperature=temperature, top_p=top_p)
        ids = model.generate(**enc, **kw)
        new = ids[:, enc["input_ids"].shape[1]:]
        results.extend(_batch_decode(tok, new, skip_special_tokens=True))

    tok.padding_side = old_side
    return [results[i * n_samples:(i + 1) * n_samples] for i in range(len(prompts))]


def free_memory():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
