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
import torch.nn.functional as F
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


class JepaTrainer(Trainer):
    """Trainer RFT dengan loss prediksi laten JEPA-T1 (spec §4).

        L      = L_token + lambda1(step) * L_jepa
        L_jepa = (1 - cos(predictor(z_A), z_B)) + lambda_vicreg * VICReg(ẑ_B)

    z_A = representasi SPAN PROMPT (BERGRAD — LoRA dilatih oleh L_token DAN
    L_jepa); z_B = representasi SPAN SOLUSI (DETACH — target stop-grad, Q4).
    SATU forward per microbatch (milik Trainer), ekstraksi span inline via
    jepa_head.span_pool — tanpa forward kedua.

    Predictor adalah submodule model (`model.predictor`) sehingga otomatis ikut
    optimizer Trainer (latih bersama LoRA; berbagi lr untuk saat ini — lr
    per-modul / `predictor_lr` adalah follow-up bila predictor underfit).

    Monitor (jepa_t1, murni Python — teruji lokal):
      - CollapseMonitor: rep_scale(z_A/z_B/ẑ) tiap std_log_every step;
        rollback otomatis lambda1 -> 0 utk ronde ini bila alert N beruntun
        (self.rolled_back).
      - GradientConflictMonitor: kelas ada (teruji) tapi BELUM di-wiring di
        sini — cosine grad(L_token) vs grad(L_jepa) yang persis butuh backward
        terpisah manual (invasif thd akumulasi Trainer); follow-up.

    Hanya diinstansiasi train_rft saat cfg["jepa_t1"]["enabled"]; bila mati
    dipakai Trainer biasa (perilaku lama).
    """

    def __init__(self, *args, jepa_cfg=None, total_steps=None, log=print, **kwargs):
        super().__init__(*args, **kwargs)
        from src import jepa_head, jepa_t1
        self._jepa_head = jepa_head
        self._jepa_t1 = jepa_t1
        raw = dict(jepa_cfg or {})
        self.jepa_cfg = jepa_t1.parse_jepa_t1_config(raw)
        self.log = log
        self.total_steps = int(total_steps) if total_steps else None
        # Predictor sebagai submodule model -> otomatis masuk optimizer Trainer.
        in_dim = self._resolve_hidden_size()
        self.predictor = jepa_head.Predictor(
            in_dim, raw.get("hidden_dim", 512),
            raw.get("predictor_layers", 2), raw.get("dropout", 0.1))
        self.model.predictor = self.predictor   # nn.Module.__setattr__ -> _modules
        # Predictor dibuat SETELAH train_rft melakukan model.to(cuda) -> default
        # masih di CPU, sedangkan Trainer tidak menjamin re-placement submodule
        # yang di-attach setelah placement. Tanpa baris ini: z_A (CUDA) vs
        # predictor (CPU) -> RuntimeError device mismatch di compute_loss.
        # Dtype sengaja fp32: autocast Trainer (fp16/bf16=True) meng-cast op
        # CUDA; path CPU (fp32) tetap konsisten.
        self.predictor.to(next(self.model.parameters()).device)
        # Monitor
        self.collapse_mon = jepa_t1.CollapseMonitor(
            self.jepa_cfg["std_alert_frac"], self.jepa_cfg["collapse_consecutive"])
        self.conflict_mon = jepa_t1.GradientConflictMonitor(
            self.jepa_cfg["grad_conflict_consecutive"])
        self.rolled_back = False
        self.lambda1_now = 0.0
        self._last_gamma = None
        self.jepa_metrics = {"std_log": [], "grad_cos_log": [], "rolled_back": False}
        self.std_log_every = max(1, int(self.jepa_cfg["std_log_every"]))

    def _resolve_hidden_size(self):
        """hidden_size Qwen3 (1024) secara defensif lintas versi peft/config."""
        cfg = getattr(self.model, "config", None)
        h = getattr(cfg, "hidden_size", None)

        if h is None:
            h = getattr(getattr(cfg, "text_config", None), "hidden_size", None)
        return int(h or 1024)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        jepa_head, jepa_t1 = self._jepa_head, self._jepa_t1
        labels = inputs.pop("labels")
        attention_mask = inputs["attention_mask"]
        outputs = model(**inputs, output_hidden_states=True)
        logits = outputs.logits
        hidden = outputs.hidden_states[-1]
        # L_token: CE standar (shift); token prompt diabaikan (-100).
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        L_token = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1), ignore_index=-100)
        # JEPA mati / sudah rollback -> murni L_token (perilaku lama).
        if not self.jepa_cfg["enabled"] or self.rolled_back:
            return (L_token, outputs) if return_outputs else L_token
        # View dari forward YANG SAMA: span prompt (bergrad) & span solusi (detach).
        prompt_mask = (labels == -100) & (attention_mask == 1)
        sol_mask = (labels != -100) & (attention_mask == 1)
        z_A = jepa_head.span_pool(hidden, prompt_mask)
        z_B = jepa_head.span_pool(hidden, sol_mask).detach()
        # lambda1(step): warmup lalu ramp linear (jepa_t1, teruji).
        step = self.state.global_step
        lambda1 = jepa_t1.lambda_schedule(
            step, self.total_steps,
            self.jepa_cfg["warmup_frac"], self.jepa_cfg["lambda_max"])
        self.lambda1_now = lambda1
        if lambda1 <= 0:
            return (L_token, outputs) if return_outputs else L_token
        # L_jepa = cosine + lambda_vicreg * VICReg(ẑ). gamma adaptif per-batch =
        # RMS std per-dim z_B (rep_scale) — varian dataset-level Fase 0.5
        # (backbone dilatih -> z_B drift; hindari extra full-dataset pass).
        z_hat = self.predictor(z_A)
        gamma = jepa_head.rep_scale(z_B)
        self._last_gamma = gamma
        L_cos = jepa_head.cosine_loss(z_hat, z_B)
        L_reg = jepa_head.vicreg_loss(z_hat, gamma, self.jepa_cfg["zeta"])
        L_jepa = L_cos + self.jepa_cfg["lambda_vicreg"] * L_reg
        loss = L_token + lambda1 * L_jepa
        # Monitor kolaps: rep_scale view ter-detach (tanpa node graf tambahan).
        if (step + 1) % self.std_log_every == 0:
            st = self.collapse_mon.record(
                jepa_head.rep_scale(z_A.detach()),
                jepa_head.rep_scale(z_B.detach()),
                jepa_head.rep_scale(z_hat.detach()))
            self.jepa_metrics["std_log"].append(
                {"step": step, "std_a": st["std_a"], "std_b": st["std_b"],
                 "std_pred": st["std_pred"], "alert": st["alert"],
                 "rollback": st["rollback"]})
            if st["rollback"] and not self.rolled_back:
                self.rolled_back = True
                self.jepa_metrics["rolled_back"] = True
                self.log(f"  [jepa-t1] KOLAPS terdeteksi di step {step} "
                         f"— rollback lambda1 -> 0 utk ronde ini")
        return (loss, outputs) if return_outputs else loss

    def save_jepa_predictor(self, path, meta=None):
        """Simpan predictor ATOMIK (tulis .partial lalu os.replace); payload
        {state_dict, arch, meta} — format sama dgn train_jepa.save_predictor
        agar load_predictor bisa membacanya. meta mis. sha adapter (inval cache)."""
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        partial = path + ".partial"
        torch.save({"state_dict": self.predictor.state_dict(),
                    "arch": self.predictor.arch,
                    "meta": meta or {}}, partial)
        os.replace(partial, path)   # atomik di POSIX
        return path

    def jepa_summary(self):
        """Dict ringkasan utk runs/ronde-N.json (field jepa / jepa_t1)."""
        cm = self.collapse_mon.state
        return {
            "enabled": self.jepa_cfg["enabled"],
            "lambda_max": self.jepa_cfg["lambda_max"],
            "lambda_final": round(float(self.lambda1_now), 6),
            "rolled_back": self.rolled_back,
            "gamma_last": self._last_gamma,
            "collapse": {k: cm[k] for k in
                         ("std_a", "std_b", "std_pred", "alert", "rollback",
                          "consecutive_alert", "n_recorded")},
            "n_std_logged": len(self.jepa_metrics["std_log"]),
            "predictor_params": sum(p.numel() for p in self.predictor.parameters()),
        }


def train_rft(model_id, examples, cfg, out_dir, log=print):
    """Latih adapter LoRA baru dari base model; simpan ke out_dir.

    cfg["train"] kunci yang dipakai: lr, epochs, max_steps (override),
    per_device_train_batch_size, gradient_accumulation_steps, max_seq_len,
    lora_r, lora_alpha, lora_dropout, logging_steps.
    Return dict statistik training.
    """
    tc = cfg.get("train", {})
    jepa_raw = cfg.get("jepa_t1", {}) or {}
    jepa_enabled = bool(jepa_raw.get("enabled", False))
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

    t_args = TrainingArguments(**targs)
    collator = make_collator(tok.pad_token_id)
    if jepa_enabled:
        # total optimizer steps utk jadwal lambda1 (warmup + ramp linear).
        import math
        eff_batch = max(1, tc.get("per_device_train_batch_size", 4)
                        * tc.get("gradient_accumulation_steps", 4))
        if tc.get("max_steps"):
            total_steps = int(tc["max_steps"])
        else:
            total_steps = math.ceil(len(ds) / eff_batch) * int(tc.get("epochs", 2))
        trainer = JepaTrainer(
            model=model, args=t_args, train_dataset=ds, data_collator=collator,
            jepa_cfg=jepa_raw, total_steps=total_steps, log=log,
        )
        log(f"  [jepa-t1] ENABLED — L_token + lambda1*L_jepa "
            f"(lambda_max={jepa_raw.get('lambda_max', 0.1)}, "
            f"total_steps~{total_steps}, "
            f"vicreg lambda={jepa_raw.get('vicreg', {}).get('lambda', 0.1)})")
    else:
        trainer = Trainer(model=model, args=t_args, train_dataset=ds,
                          data_collator=collator)
    train_result = trainer.train() or {}

    # JEPA-T1: lepas predictor dari model SEBELUM save_pretrained agar save
    # adapter bersih (predictor disimpan terpisah di bawah). Referensi
    # trainer.predictor tetap memegang bobot terlatih.
    if jepa_enabled and "predictor" in getattr(model, "_modules", {}):
        model._modules.pop("predictor", None)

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

    # loss step terakhir dari log_history; fallback ke hasil train() — di
    # transformers v5 log_history tidak memuat entri per-step 'loss' (hanya
    # ringkasan akhir 'train_loss'), smoke Colab 2026-12-23 menunjukkan loss=None.
    loss = None
    history = getattr(getattr(trainer, "state", None), "log_history", None) or []
    for entry in reversed(history):
        if "loss" in entry:
            loss = round(float(entry["loss"]), 4)
            break
    if loss is None and train_result.get("train_loss") is not None:
        loss = round(float(train_result["train_loss"]), 4)

    adapter_file = os.path.join(out_dir, "adapter_model.safetensors")
    sha = None
    if os.path.exists(adapter_file):
        h = hashlib.sha256()
        with open(adapter_file, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()[:16]

    result = {
        "train_loss": loss,
        "n_examples": len(ds),
        "skipped_long": ds.skipped,
        "adapter_dir": out_dir,
        "adapter_sha256_16": sha,
        "dtype": str(dtype),
    }
    if jepa_enabled:
        # Simpan predictor ATOMIK ke out_dir/jepa/predictor.pt (+ meta sha adapter
        # utk invalidasi cache embedding JEPA — model_tag = id|sha adapter).
        trainer.save_jepa_predictor(
            os.path.join(out_dir, "jepa", "predictor.pt"),
            meta={"adapter_sha256_16": sha, "n_examples": len(ds),
                  "dtype": str(dtype)})
        result["jepa"] = trainer.jepa_summary()
        log(f"  [jepa-t1] predictor -> {out_dir}/jepa/predictor.pt "
            f"({result['jepa']['predictor_params']} param, "
            f"rollback={result['jepa']['rolled_back']}, "
            f"lambda_final={result['jepa']['lambda_final']})")
    return result
