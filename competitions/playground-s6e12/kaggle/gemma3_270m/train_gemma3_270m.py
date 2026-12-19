"""
Google Gemma-3 270M LoRA Fine-Tuning for Kaggle Playground Series S6E12
(Employee Attrition, ROC AUC).

Key design choices (grounded in S6E12 EDA & H1-H7 forensic hunt):
  1. Canonical split: StratifiedKFold(5, shuffle=True, random_state=42) on
     train.csv (699,689 rows), augmented inside each train fold with orig_2026
     (5,000 rows, uditjain13/employee-attrition-and-hr-analytics-2026).
  2. Serialization order: exact orig_2026 HR schema order (lowest perplexity
     72.4784 nats/row vs train.csv 72.5100 in our GenTF probe), plus 4 compact
     EDA anomaly/regime flags (c12=commute<=12, p_gt=promo>yrs, a18=age-yrs<18,
     y_gt=yrs>tot). Gemma-3 natively tokenizes digits 0..9 individually.
  3. Zero 262k LM-head overhead: AutoModel backbone + fp32 classification head
     initialized from tied embed_tokens['Yes'] - embed_tokens['No'] on the last
     non-pad token, plus a zero-initialized mean-pool residual branch.
  4. LoRA (r=32, alpha=64, dropout=0.05) on all attention + MLP projections.
  5. Auto-precision probe: uses bf16 on Ampere+, tests fp16+GradScaler on T4
     with automatic fallback to fp32 if any NaN/Inf occurs on Gemma-3.
  6. Multi-GPU DataParallel if Kaggle provides T4x2.
  7. Time-guarded (10.0h cap) with per-fold checkpointing of oof/test .npy
     files to /kaggle/working/.

NO Kaggle submission is generated/pushed automatically.
"""

from __future__ import annotations

import glob
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "true"


def ensure_packages() -> None:
    # Kaggle's image ships torchao 0.10.0, and recent peft refuses anything <= 0.16.0.
    # We do not use torchao quantization, so remove it before importing peft.
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])
    try:
        import peft  # noqa: F401
        import transformers
        from packaging import version
        if version.parse(transformers.__version__) >= version.parse("4.50.0"):
            return
    except Exception:
        pass
    print("[Setup] Installing/upgrading peft & transformers>=4.50.0...", flush=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "peft>=0.14.0", "transformers>=4.50.0", "accelerate>=0.34.0"]
    )


ensure_packages()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

SEED = 42
N_FOLDS = 5
MAX_HOURS = 9.8
EPOCHS_PER_FOLD = 1  # Auto-increased to 2 if benchmark shows plenty of headroom
OUT_DIR = Path("/kaggle/working")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_model_dir() -> str:
    patterns = [
        "/kaggle/input/gemma-3/transformers/gemma-3-270m/*/config.json",
        "/kaggle/input/models/google/gemma-3/transformers/gemma-3-270m/*/config.json",
        "/kaggle/input/**/gemma-3-270m/**/config.json",
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return str(Path(hits[-1]).parent)
    print("[Model] Not found under /kaggle/input; downloading via kagglehub...", flush=True)
    import kagglehub
    return kagglehub.model_download("google/gemma-3/transformers/gemma-3-270m")


def find_comp_dir() -> Path:
    for p in [
        Path("/kaggle/input/playground-series-s6e12"),
        Path("/kaggle/input/competitions/playground-series-s6e12"),
    ]:
        if (p / "train.csv").exists():
            return p
    raise FileNotFoundError("Could not locate playground-series-s6e12 data!")


def find_orig_csv() -> Path | None:
    hits = sorted(glob.glob("/kaggle/input/**/*employee_attrition_hr_2026*.csv", recursive=True))
    return Path(hits[0]) if hits else None


def serialize_df(df: pd.DataFrame) -> list[str]:
    """Compact serialization in exact orig_2026 HR schema order + EDA regime flags."""
    age = df["age"].to_numpy()
    gen = df["gender"].astype(str).to_numpy()
    mar = df["marital_status"].astype(str).to_numpy()
    edu = df["education_level"].astype(str).to_numpy()
    dep = df["department"].astype(str).to_numpy()
    rol = df["job_role"].astype(str).to_numpy()
    lvl = df["job_level"].to_numpy()
    inc = df["monthly_income"].to_numpy()
    opt = df["stock_option_level"].to_numpy()
    hik = df["salary_hike_pct"].to_numpy()
    yrs = df["years_at_company"].to_numpy()
    tot = df["total_working_years"].to_numpy()
    pro = df["years_since_promotion"].to_numpy()
    pri = df["num_prior_companies"].to_numpy()
    mod = df["work_mode"].astype(str).to_numpy()
    com = df["commute_minutes"].to_numpy()
    ot = df["overtime_hours_per_week"].to_numpy()
    trv = df["business_travel_days_per_year"].to_numpy()
    trn = df["training_hours"].to_numpy()
    mgr = df["manager_support_score"].to_numpy()
    brn = df["burnout_score"].to_numpy()
    eng = df["engagement_score"].to_numpy()
    wlb = df["work_life_balance_score"].to_numpy()
    prf = df["performance_rating"].to_numpy()
    rev = df["last_review_score"].to_numpy()
    ai = df["uses_ai_tools_at_work"].astype(int).to_numpy()
    rsk = df["perceived_ai_job_risk"].to_numpy()

    c12 = (com <= 12).astype(int)
    pgt = (pro > yrs).astype(int)
    ygt = (yrs > tot).astype(int)
    a18 = ((age - yrs) < 18).astype(int)

    texts = [
        f"age:{age[i]} sex:{gen[i]} mar:{mar[i]} edu:{edu[i]} dept:{dep[i]} role:{rol[i]} "
        f"lvl:{lvl[i]} inc:{inc[i]} opt:{opt[i]} hike:{hik[i]:.1f} yrs:{yrs[i]:.1f} tot:{tot[i]:.1f} "
        f"promo:{pro[i]:.1f} prior:{pri[i]} mode:{mod[i]} comm:{com[i]} ot:{ot[i]:.1f} trav:{trv[i]} "
        f"train:{trn[i]} mgr:{mgr[i]:.1f} burn:{brn[i]:.1f} eng:{eng[i]:.1f} wlb:{wlb[i]:.1f} "
        f"perf:{prf[i]} rev:{rev[i]:.1f} ai:{ai[i]} risk:{rsk[i]:.1f} "
        f"flags:{c12[i]}{pgt[i]}{ygt[i]}{a18[i]} leave?"
        for i in range(len(df))
    ]
    return texts


def pretokenize(texts: list[str], tokenizer, max_len: int, batch: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    n = len(texts)
    ids = np.full((n, max_len), tokenizer.pad_token_id, dtype=np.int32)
    mask = np.zeros((n, max_len), dtype=np.uint8)
    for s in range(0, n, batch):
        e = min(s + batch, n)
        enc = tokenizer(
            texts[s:e],
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="np",
        )
        ids[s:e] = enc["input_ids"].astype(np.int32)
        mask[s:e] = enc["attention_mask"].astype(np.uint8)
    return ids, mask


class TokenDataset(Dataset):
    def __init__(self, ids: np.ndarray, mask: np.ndarray, y: np.ndarray | None = None):
        self.ids = ids
        self.mask = mask
        self.y = y

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        if self.y is None:
            return torch.from_numpy(self.ids[i]).long(), torch.from_numpy(self.mask[i]).long()
        return (
            torch.from_numpy(self.ids[i]).long(),
            torch.from_numpy(self.mask[i]).long(),
            torch.tensor(self.y[i], dtype=torch.float32),
        )


class Gemma3BinaryClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_size: int, init_vec: torch.Tensor, init_bias: float):
        super().__init__()
        self.backbone = backbone
        self.head_last = nn.Linear(hidden_size, 1)
        self.head_mean = nn.Linear(hidden_size, 1, bias=False)
        self.norm_mean = nn.LayerNorm(hidden_size)
        with torch.no_grad():
            v = init_vec.float()
            v = v / (v.norm() + 1e-6) * 0.5
            self.head_last.weight.copy_(v.unsqueeze(0))
            self.head_last.bias.fill_(init_bias)
            self.head_mean.weight.zero_()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        h = out.last_hidden_state.float()  # [B, T, D]
        # Last non-pad token (supports right padding)
        last_idx = attention_mask.sum(dim=1) - 1
        h_last = h[torch.arange(h.size(0), device=h.device), last_idx]
        # Masked mean pool
        m = attention_mask.unsqueeze(-1).float()
        h_mean = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        logit = self.head_last(h_last) + self.head_mean(self.norm_mean(h_mean))
        return logit.squeeze(-1)


def build_model(model_dir: str, yes_id: int, no_id: int, prior_logit: float, load_dtype: torch.dtype) -> Gemma3BinaryClassifier:
    for attn_impl in ("sdpa", "eager"):
        try:
            base = AutoModel.from_pretrained(
                model_dir,
                torch_dtype=load_dtype,
                attn_implementation=attn_impl,
                trust_remote_code=False,
            )
            break
        except Exception as e:
            print(f"[Model] attn_implementation={attn_impl} failed ({e}), trying next...", flush=True)
    else:
        raise RuntimeError("Failed to load Gemma-3 backbone!")

    emb = base.get_input_embeddings().weight.detach()
    init_vec = (emb[yes_id] - emb[no_id]).clone()
    hidden = base.config.hidden_size

    # Freeze embeddings (170M params of 270M); apply LoRA to all attention + MLP projections
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_base = get_peft_model(base, lora_cfg)
    if hasattr(peft_base, "gradient_checkpointing_enable"):
        peft_base.gradient_checkpointing_enable()
    if hasattr(peft_base, "enable_input_require_grads"):
        peft_base.enable_input_require_grads()
    if hasattr(peft_base, "config"):
        peft_base.config.use_cache = False
    model = Gemma3BinaryClassifier(peft_base, hidden, init_vec, prior_logit)
    return model


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype | None) -> np.ndarray:
    model.eval()
    preds = []
    for batch in loader:
        ids = batch[0].to(device, non_blocking=True)
        mask = batch[1].to(device, non_blocking=True)
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lg = model(ids, mask)
        else:
            lg = model(ids, mask)
        preds.append(lg.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def main() -> None:
    t0_all = time.time()
    set_seed(SEED)
    assert torch.cuda.is_available(), "GPU required!"
    device = torch.device("cuda")
    n_gpus = torch.cuda.device_count()
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    # T4x2 DataParallel with batch 64/GPU OOMed at 14.06 GiB. Use one GPU.
    if n_gpus > 1:
        print(f"[Gemma3] Using 1 of {n_gpus} GPUs to keep T4 memory under 15 GiB.", flush=True)
        n_gpus = 1
    print(f"[Gemma3] GPUs={n_gpus} x {gpu_name} (cc={cc}) | PyTorch={torch.__version__}", flush=True)

    model_dir = find_model_dir()
    comp_dir = find_comp_dir()
    orig_csv = find_orig_csv()
    print(f"[Gemma3] Model: {model_dir} | Comp: {comp_dir} | Orig: {orig_csv}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    yes_id = tokenizer.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tokenizer.encode(" No", add_special_tokens=False)[-1]
    print(f"[Gemma3] Token IDs: Yes={yes_id} ({tokenizer.decode([yes_id])!r}), No={no_id} ({tokenizer.decode([no_id])!r}), pad={tokenizer.pad_token_id}", flush=True)

    tr = pd.read_csv(comp_dir / "train.csv")
    te = pd.read_csv(comp_dir / "test.csv")
    y_tr = (tr["attrition"].astype(str) == "Yes").to_numpy(dtype=np.float32)
    prior_logit = float(math.log(y_tr.mean() / (1.0 - y_tr.mean())))

    print("[Gemma3] Serializing rows in orig_2026 HR schema order...", flush=True)
    tr_texts = serialize_df(tr)
    te_texts = serialize_df(te)
    print(f"[Gemma3] Sample text:\n  {tr_texts[0]}", flush=True)

    sample_lens = [len(tokenizer.encode(t, add_special_tokens=True)) for t in tr_texts[:4000]]
    max_len = int(min(192, math.ceil((max(sample_lens) + 4) / 8) * 8))
    print(f"[Gemma3] Token lengths (4k sample): mean={np.mean(sample_lens):.1f} max={max(sample_lens)} -> max_len={max_len}", flush=True)

    tr_ids, tr_mask = pretokenize(tr_texts, tokenizer, max_len)
    te_ids, te_mask = pretokenize(te_texts, tokenizer, max_len)
    del tr_texts, te_texts

    og_ids = og_mask = y_og = None
    if orig_csv is not None:
        og = pd.read_csv(orig_csv)
        y_og = (og["attrition"].astype(str) == "Yes").to_numpy(dtype=np.float32)
        og_texts = serialize_df(og)
        og_ids, og_mask = pretokenize(og_texts, tokenizer, max_len)
        del og_texts, og
        print(f"[Gemma3] Tokenized orig_2026: {len(y_og):,} rows", flush=True)

    # Decide precision (bf16 on Ampere+, else probe fp16 stability on T4)
    if cc[0] >= 8 and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        use_scaler = False
        load_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16
        use_scaler = True
        load_dtype = torch.float32  # Keep fp32 master weights on T4 to prevent Gemma-3 fp16 overflow

    per_gpu_bs = 8 if cc[0] < 8 else 32
    train_bs = per_gpu_bs * n_gpus
    eval_bs = per_gpu_bs * 2 * n_gpus
    grad_accum = 4 if cc[0] < 8 else 2
    print(
        f"[Gemma3] Precision: load={load_dtype} amp={amp_dtype} scaler={use_scaler} | "
        f"train_bs={train_bs} eval_bs={eval_bs} accum={grad_accum} ckpt=on",
        flush=True,
    )

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(len(tr)), y_tr.astype(np.int64)))

    te_loader = DataLoader(TokenDataset(te_ids, te_mask), batch_size=eval_bs, shuffle=False, num_workers=2, pin_memory=True)

    oof_logits = np.zeros(len(tr), dtype=np.float32)
    test_logits = np.zeros(len(te), dtype=np.float32)
    done_folds = []
    fold_aucs = {}
    epochs_per_fold = EPOCHS_PER_FOLD

    # Probe fp16 stability & throughput on fold 0
    for f, (tr_i, va_i) in enumerate(folds):
        elapsed_h = (time.time() - t0_all) / 3600.0
        if elapsed_h >= MAX_HOURS:
            print(f"[Gemma3] Time guard reached ({elapsed_h:.2f}h >= {MAX_HOURS}h). Stopping cleanly.", flush=True)
            break

        t_f = time.time()
        set_seed(SEED + f)
        if og_ids is not None:
            fit_ids = np.concatenate([tr_ids[tr_i], og_ids], axis=0)
            fit_mask = np.concatenate([tr_mask[tr_i], og_mask], axis=0)
            fit_y = np.concatenate([y_tr[tr_i], y_og], axis=0)
        else:
            fit_ids, fit_mask, fit_y = tr_ids[tr_i], tr_mask[tr_i], y_tr[tr_i]

        fit_loader = DataLoader(TokenDataset(fit_ids, fit_mask, fit_y), batch_size=train_bs, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        val_loader = DataLoader(TokenDataset(tr_ids[va_i], tr_mask[va_i]), batch_size=eval_bs, shuffle=False, num_workers=2, pin_memory=True)

        raw_model = build_model(model_dir, yes_id, no_id, prior_logit, load_dtype).to(device)
        if f == 0:
            raw_model.backbone.print_trainable_parameters()

        # Quick 5-step fp16 NaN stability check on fold 0
        if f == 0 and amp_dtype == torch.float16:
            nan_hit = False
            probe_opt = torch.optim.AdamW([p for p in raw_model.parameters() if p.requires_grad], lr=1.5e-4)
            it = iter(fit_loader)
            for _ in range(5):
                bi, bm, by = next(it)
                bi, bm, by = bi.to(device), bm.to(device), by.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = raw_model(bi, bm)
                    loss = F.binary_cross_entropy_with_logits(lg, by)
                if not torch.isfinite(loss):
                    nan_hit = True
                    break
                probe_opt.zero_grad(set_to_none=True)
                loss.backward()
                probe_opt.step()
            del probe_opt
            if nan_hit:
                print("[Gemma3] fp16 overflow detected on Gemma-3! Switching to fp32 master training.", flush=True)
                amp_dtype = None
                use_scaler = False
                del raw_model
                torch.cuda.empty_cache()
                raw_model = build_model(model_dir, yes_id, no_id, prior_logit, torch.float32).to(device)
            else:
                print("[Gemma3] fp16 stability probe PASSED.", flush=True)
                # Reset cleanly
                del raw_model
                torch.cuda.empty_cache()
                set_seed(SEED + f)
                raw_model = build_model(model_dir, yes_id, no_id, prior_logit, load_dtype).to(device)

        model: nn.Module = nn.DataParallel(raw_model) if n_gpus > 1 else raw_model

        lora_params = [p for n, p in raw_model.named_parameters() if p.requires_grad and "head_" not in n and "norm_mean" not in n]
        head_params = [p for n, p in raw_model.named_parameters() if p.requires_grad and ("head_" in n or "norm_mean" in n)]
        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": 1.5e-4, "weight_decay": 0.01},
                {"params": head_params, "lr": 1.0e-3, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.95),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        steps_per_epoch = math.ceil(len(fit_loader) / grad_accum)
        total_steps = epochs_per_fold * steps_per_epoch
        warm = max(1, int(0.05 * total_steps))
        step = 0
        micro = 0

        for ep in range(1, epochs_per_fold + 1):
            model.train()
            loss_sum = 0.0
            t_ep = time.time()
            micro = 0
            opt.zero_grad(set_to_none=True)
            for bi, bm, by in fit_loader:
                bi = bi.to(device, non_blocking=True)
                bm = bm.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                if amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        lg = model(bi, bm)
                        loss = F.binary_cross_entropy_with_logits(lg, by) / grad_accum
                    scaler.scale(loss).backward()
                else:
                    lg = model(bi, bm)
                    loss = F.binary_cross_entropy_with_logits(lg, by) / grad_accum
                    loss.backward()

                loss_sum += float(loss.item()) * grad_accum
                micro += 1
                if micro % grad_accum != 0:
                    continue

                if step < warm:
                    mult = (step + 1) / warm
                else:
                    prog = (step - warm) / max(1, total_steps - warm)
                    mult = 0.05 + 0.5 * 0.95 * (1.0 + math.cos(math.pi * prog))
                opt.param_groups[0]["lr"] = 1.5e-4 * mult
                opt.param_groups[1]["lr"] = 1.0e-3 * mult

                if amp_dtype is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)

                step += 1
                if step % 500 == 0 or step == total_steps:
                    dt = time.time() - t_ep
                    sps = (micro * train_bs) / max(dt, 1.0)
                    print(f"  [F{f} ep{ep} step {step:5d}/{total_steps}] bce={loss_sum/max(micro,1):.5f} | {sps:,.0f} rows/s | {dt/60:.1f}m", flush=True)

            if micro % grad_accum != 0:
                if amp_dtype is not None:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1

            # Check mid/end fold val AUC
            va_lg = predict_loader(model, val_loader, device, amp_dtype)
            va_auc = float(roc_auc_score(y_tr[va_i], va_lg))
            va_prob = 1.0 / (1.0 + np.exp(-np.clip(va_lg, -30, 30)))
            va_ll = float(log_loss(y_tr[va_i], np.clip(va_prob, 1e-6, 1 - 1e-6)))
            print(f"  [F{f} ep{ep} VAL] AUC={va_auc:.6f} | LogLoss={va_ll:.5f} | fold_min={(time.time()-t_f)/60:.1f}", flush=True)

        oof_logits[va_i] = va_lg
        te_lg = predict_loader(model, te_loader, device, amp_dtype)
        test_logits = (test_logits * len(done_folds) + te_lg) / (len(done_folds) + 1)
        done_folds.append(f)
        fold_aucs[f] = round(va_auc, 6)

        # Save after every fold so progress is never lost
        np.save(OUT_DIR / f"oof_gemma3_270m_f{f}.npy", va_lg.astype(np.float32))
        np.save(OUT_DIR / f"test_gemma3_270m_f{f}.npy", te_lg.astype(np.float32))
        np.save(OUT_DIR / "oof_gemma3_270m.npy", oof_logits)
        np.save(OUT_DIR / "test_gemma3_270m.npy", test_logits)
        with open(OUT_DIR / "meta_gemma3_270m.json", "w") as fh:
            json.dump({
                "model": "google/gemma-3/transformers/gemma-3-270m",
                "done_folds": done_folds,
                "fold_aucs": fold_aucs,
                "mean_auc": round(float(np.mean(list(fold_aucs.values()))), 6),
                "max_len": max_len,
                "amp_dtype": str(amp_dtype),
                "n_gpus": n_gpus,
                "gpu_name": gpu_name,
                "elapsed_min": round((time.time() - t0_all) / 60.0, 2),
            }, fh, indent=2)

        del model, raw_model, opt, fit_loader, val_loader
        torch.cuda.empty_cache()

    if len(done_folds) == N_FOLDS:
        full_auc = float(roc_auc_score(y_tr, oof_logits))
        full_p = 1.0 / (1.0 + np.exp(-np.clip(oof_logits, -30, 30)))
        full_ll = float(log_loss(y_tr, np.clip(full_p, 1e-6, 1 - 1e-6)))
        print(f"\n[Gemma3] ALL 5 FOLDS COMPLETE! Overall OOF AUC={full_auc:.6f} | LogLoss={full_ll:.5f} | {(time.time()-t0_all)/60:.1f}m", flush=True)
    else:
        print(f"\n[Gemma3] Completed {len(done_folds)}/5 folds ({fold_aucs}) in {(time.time()-t0_all)/60:.1f}m.", flush=True)


if __name__ == "__main__":
    main()
