"""
Transductive Multi-Order Digit-Level Causal Generative Transformer (GenTF)
for Kaggle Playground Series S6E12 (Employee Attrition, ROC AUC).

Why GenTF:
- S6E12 is synthetically generated over discrete tokens (26/27 cols <= 320
  unique values; 11 1-decimal floats; monthly_income integer).
- H1-H7 forensic study proved classical tabular GBDTs/MLPs/FE saturate around
  Part4_v35 (0.837823 OOF). A causal generative transformer computes the exact
  Bayes log-likelihood ratio:
      LLR_gen(x; pi) = log P(x, y=1; pi) - log P(x, y=0; pi)
  and leverages all 1,004,556 train + test + orig_2026 rows via transductive
  unsupervised pretraining (features X only -- zero target leakage).

Architecture:
- Exact lossless tokenization: 42 feature slots (11 floats -> (int, dec),
  monthly_income -> 5 base-10 digits, 15 discrete cols -> 1 exact token each),
  keeping multi-slot columns contiguous when permuting the 27 column groups.
- Disjoint per-slot vocabulary (V ~ 770) with exact precomputed [S, V] additive
  mask so cross-entropy & log-probs are strictly normalized per target slot.
- Order-agnostic next-slot query embedding:
      h[t] = tok_emb(tok[t]) + cur_slot_emb(slot[t]) + nxt_slot_emb(slot[t+1])
- Pre-LN RMSNorm + SwiGLU + PyTorch SDPA causal attention (bf16 on RTX 4050).
- All 1M token rows live directly in GPU VRAM (~84 MB int16).

Stages:
- Phase 0: RTX 4050 throughput benchmark & runtime auto-calibration (~35-40 min).
- Phase 1: Column-order perplexity probe (train_native vs orig_native vs
           train_reverse vs importance_desc).
- Phase 2: Stage A transductive unsupervised pretraining on 1M X-only rows
           + unsupervised row perplexity NLL(x) export.
- Phase 3: Stage B 5-fold dual-mode (y-first Bayes generative + y-last
           discriminative) fine-tuning on canonical StratifiedKFold(5, seed=42)
           augmented with orig_2026, with multi-permutation TTA (K=6..8) and
           per-fold checkpointing.
- Phase 4: Strict nested 5-fold adds_anything vs Part4_v35 (0.837823) and
           av_stack (0.836618), plus NLL residual diagnostic & markdown report.

NO Kaggle submissions are made by this script.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\playground-s6e12")
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5
VARIANT = os.environ.get("GENTF_VARIANT", "small").strip().lower()
if VARIANT not in {"small", "base"}:
    raise ValueError(f"Unknown GENTF_VARIANT={VARIANT!r}; use 'small' or 'base'")
TAG = f"gentf_{VARIANT}"
DISPLAY_NAME = "GenTF-Base" if VARIANT == "base" else "GenTF-Small"
TARGET_TOTAL_MINUTES = 180.0 if VARIANT == "base" else 38.0

FLOAT_COLS = [
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "overtime_hours_per_week",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "last_review_score",
    "perceived_ai_job_risk",
]

IMPORTANCE_ORDER = [
    "burnout_score",
    "engagement_score",
    "manager_support_score",
    "salary_hike_pct",
    "overtime_hours_per_week",
    "years_since_promotion",
    "work_life_balance_score",
    "perceived_ai_job_risk",
    "job_role",
    "work_mode",
    "performance_rating",
    "last_review_score",
    "num_prior_companies",
    "years_at_company",
    "commute_minutes",
    "job_level",
    "monthly_income",
    "department",
    "training_hours",
    "total_working_years",
    "age",
    "business_travel_days_per_year",
    "education_level",
    "stock_option_level",
    "marital_status",
    "gender",
    "uses_ai_tools_at_work",
]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_probit(x: np.ndarray) -> np.ndarray:
    r = (rankdata(x) - 0.5) / len(x)
    return norm.ppf(np.clip(r, 1e-6, 1.0 - 1e-6))


class LosslessTokenizer:
    """Lossless discrete + digit-level tokenizer with disjoint per-slot vocabs."""

    def __init__(self, tr: pd.DataFrame, te: pd.DataFrame, og: pd.DataFrame):
        self.tr_cols = [c for c in tr.columns if c not in ("id", "attrition")]
        self.og_cols = [c for c in og.columns if c not in ("employee_id", "id", "attrition") and c in self.tr_cols]
        assert len(self.tr_cols) == 27 and set(self.tr_cols) == set(self.og_cols)

        df_all = pd.concat(
            [tr[self.tr_cols], te[self.tr_cols], og[self.tr_cols]],
            axis=0,
            ignore_index=True,
        )
        n_all = len(df_all)

        # Special tokens at IDs 0, 1, 2
        self.BOS_ID = 0
        self.Y_NO_ID = 1
        self.Y_YES_ID = 2
        cur_offset = 3

        self.slot_names: List[str] = []
        self.slot_ranges: List[Tuple[int, int]] = []  # [lo, hi) for each feature slot
        self.col_to_slots: Dict[str, List[int]] = {}
        arrays: List[np.ndarray] = []

        def add_slot(name: str, vals: np.ndarray, fixed_values: List | None = None) -> int:
            nonlocal cur_offset
            s_idx = len(self.slot_names)
            self.slot_names.append(name)
            if fixed_values is not None:
                vocab = fixed_values
                mapping = {v: i for i, v in enumerate(vocab)}
                codes = np.array([mapping[v] for v in vals], dtype=np.int32)
            else:
                uniq = sorted(pd.unique(vals))
                mapping = {v: i for i, v in enumerate(uniq)}
                codes = np.array([mapping[v] for v in vals], dtype=np.int32)
                vocab = uniq
            lo = cur_offset
            hi = cur_offset + len(vocab)
            cur_offset = hi
            self.slot_ranges.append((lo, hi))
            arrays.append((codes + lo).astype(np.int16))
            return s_idx

        mi_max = int(df_all["monthly_income"].max())
        self.mi_digits = max(5, len(str(mi_max)))

        for col in self.tr_cols:
            s = df_all[col]
            if col == "monthly_income":
                arr = s.to_numpy(dtype=np.int64)
                slots = []
                for p in range(self.mi_digits - 1, -1, -1):
                    d = ((arr // (10 ** p)) % 10).astype(np.int64)
                    slots.append(add_slot(f"mi_d{p}", d, fixed_values=list(range(10))))
                self.col_to_slots[col] = slots
            elif col in FLOAT_COLS:
                q = np.rint(s.to_numpy(dtype=np.float64) * 10.0).astype(np.int64)
                ip = q // 10
                dp = np.abs(q) % 10
                s_int = add_slot(f"{col}_int", ip)
                s_dec = add_slot(f"{col}_dec", dp, fixed_values=list(range(10)))
                self.col_to_slots[col] = [s_int, s_dec]
            else:
                if pd.api.types.is_bool_dtype(s):
                    vals = s.to_numpy(dtype=np.int64)
                elif pd.api.types.is_numeric_dtype(s):
                    vals = s.to_numpy(dtype=np.int64)
                else:
                    vals = s.astype(str).to_numpy()
                s_id = add_slot(col, vals)
                self.col_to_slots[col] = [s_id]

        self.M = len(self.slot_names)  # Feature slots 0..M-1
        self.Y_SLOT = self.M
        self.BOS_SLOT = self.M + 1
        self.N_SLOTS = self.M + 2
        self.V = cur_offset

        # Precompute additive log-softmax mask [N_SLOTS, V] (0 for valid, -1e4 for invalid)
        # Note: -1e4 is safe in bf16 and leaves exp(-1e4) == 0.
        mask = torch.full((self.N_SLOTS, self.V), -1e4, dtype=torch.float32)
        for s_idx, (lo, hi) in enumerate(self.slot_ranges):
            mask[s_idx, lo:hi] = 0.0
        mask[self.Y_SLOT, self.Y_NO_ID] = 0.0
        mask[self.Y_SLOT, self.Y_YES_ID] = 0.0
        mask[self.BOS_SLOT, self.BOS_ID] = 0.0
        self.slot_mask = mask

        X_all = np.stack(arrays, axis=1)  # [n_all, M] int16
        assert X_all.shape == (n_all, self.M)
        self.n_tr = len(tr)
        self.n_te = len(te)
        self.n_og = len(og)
        self.X_all = X_all

        # Named column-group orders (each is a list of 27 column names)
        self.orders_cols: Dict[str, List[str]] = {
            "train_native": list(self.tr_cols),
            "orig_native": list(self.og_cols),
            "train_reverse": list(reversed(self.tr_cols)),
            "importance_desc": [c for c in IMPORTANCE_ORDER if c in self.tr_cols],
        }
        # Map 0..26 -> slot indices
        self.group_slots: List[List[int]] = [self.col_to_slots[c] for c in self.tr_cols]

    def cols_to_slot_perm(self, col_order: List[str]) -> np.ndarray:
        out: List[int] = []
        for c in col_order:
            out.extend(self.col_to_slots[c])
        return np.array(out, dtype=np.int64)

    def random_slot_perm(self, rng: np.random.Generator) -> np.ndarray:
        g = rng.permutation(len(self.group_slots))
        out: List[int] = []
        for idx in g:
            out.extend(self.group_slots[int(idx)])
        return np.array(out, dtype=np.int64)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class CausalBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.attn_drop = dropout
        self.resid_drop = nn.Dropout(dropout)
        self.n2 = RMSNorm(d)
        self.ffn = SwiGLU(d, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dp = self.attn_drop if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.resid_drop(self.proj(y))
        x = x + self.resid_drop(self.ffn(self.n2(x)))
        return x


class GenTF(nn.Module):
    """Order-agnostic next-slot-query causal generative Transformer."""

    def __init__(
        self,
        vocab_size: int,
        n_slots: int,
        slot_mask: torch.Tensor,
        d_model: int = 192,
        n_layers: int = 6,
        n_heads: int = 6,
        d_ff: int = 512,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.cur_slot_emb = nn.Embedding(n_slots, d_model)
        self.nxt_slot_emb = nn.Embedding(n_slots, d_model)
        self.pos_emb = nn.Embedding(n_slots + 2, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [CausalBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying improves sample efficiency on discrete tabular tokens
        self.head.weight = self.tok_emb.weight
        self.register_buffer("slot_mask", slot_mask)  # [N_SLOTS, V]

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        in_tok: torch.Tensor,      # [B, T] long
        cur_slot: torch.Tensor,    # [T] long (shared across batch!)
        nxt_slot: torch.Tensor,    # [T] long (shared across batch!)
    ) -> torch.Tensor:
        T = in_tok.size(1)
        pos = torch.arange(T, device=in_tok.device)
        x = (
            self.tok_emb(in_tok)
            + self.cur_slot_emb(cur_slot)[None, :, :]
            + self.nxt_slot_emb(nxt_slot)[None, :, :]
            + self.pos_emb(pos)[None, :, :]
        )
        x = self.emb_drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        logits = self.head(x)  # [B, T, V]
        # Mask strictly to valid vocabulary slice of each target slot
        logits = logits + self.slot_mask[nxt_slot][None, :, :].to(logits.dtype)
        return logits


def set_dropout(model: GenTF, p: float) -> None:
    model.emb_drop.p = p
    for blk in model.blocks:
        blk.attn_drop = p
        blk.resid_drop.p = p
        blk.ffn.drop.p = p


def build_batch_x_only(
    X_gpu: torch.Tensor,
    idx: torch.Tensor,
    perm_t: torch.Tensor,
    bos_id: int,
    bos_slot: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sequence: [BOS, x_{p0}, ..., x_{p(M-1)}] -> predict [x_{p0}, ..., x_{p(M-1)}]."""
    B = idx.size(0)
    M = perm_t.size(0)
    x = X_gpu.index_select(0, idx).index_select(1, perm_t).long()  # [B, M]
    bos = torch.full((B, 1), bos_id, dtype=torch.long, device=X_gpu.device)
    in_tok = torch.cat([bos, x[:, :-1]], dim=1)  # [B, M]
    tgt_tok = x                                   # [B, M]
    bs = torch.tensor([bos_slot], dtype=torch.long, device=X_gpu.device)
    cur_slot = torch.cat([bs, perm_t[:-1]], dim=0)
    nxt_slot = perm_t
    return in_tok, cur_slot, nxt_slot, tgt_tok


def build_batch_y_first(
    X_gpu: torch.Tensor,
    idx: torch.Tensor,
    y_tok: torch.Tensor,   # [B] long (Y_NO_ID or Y_YES_ID)
    perm_t: torch.Tensor,
    bos_id: int,
    bos_slot: int,
    y_slot: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sequence: [BOS, Y, x_{p0}, ..., x_{p(M-1)}] -> predict [Y, x_{p0}, ..., x_{p(M-1)}]."""
    B = idx.size(0)
    x = X_gpu.index_select(0, idx).index_select(1, perm_t).long()  # [B, M]
    bos = torch.full((B, 1), bos_id, dtype=torch.long, device=X_gpu.device)
    in_tok = torch.cat([bos, y_tok[:, None], x[:, :-1]], dim=1)  # [B, M+1]
    tgt_tok = torch.cat([y_tok[:, None], x], dim=1)               # [B, M+1]
    bs = torch.tensor([bos_slot], dtype=torch.long, device=X_gpu.device)
    ys = torch.tensor([y_slot], dtype=torch.long, device=X_gpu.device)
    cur_slot = torch.cat([bs, ys, perm_t[:-1]], dim=0)
    nxt_slot = torch.cat([ys, perm_t], dim=0)
    return in_tok, cur_slot, nxt_slot, tgt_tok


def build_batch_y_last(
    X_gpu: torch.Tensor,
    idx: torch.Tensor,
    y_tok: torch.Tensor,   # [B] long
    perm_t: torch.Tensor,
    bos_id: int,
    bos_slot: int,
    y_slot: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sequence: [BOS, x_{p0}, ..., x_{p(M-1)}, Y] -> predict [x_{p0}, ..., x_{p(M-1)}, Y]."""
    B = idx.size(0)
    x = X_gpu.index_select(0, idx).index_select(1, perm_t).long()  # [B, M]
    bos = torch.full((B, 1), bos_id, dtype=torch.long, device=X_gpu.device)
    in_tok = torch.cat([bos, x], dim=1)                  # [B, M+1]
    tgt_tok = torch.cat([x, y_tok[:, None]], dim=1)      # [B, M+1]
    bs = torch.tensor([bos_slot], dtype=torch.long, device=X_gpu.device)
    ys = torch.tensor([y_slot], dtype=torch.long, device=X_gpu.device)
    cur_slot = torch.cat([bs, perm_t], dim=0)
    nxt_slot = torch.cat([perm_t, ys], dim=0)
    return in_tok, cur_slot, nxt_slot, tgt_tok


@torch.no_grad()
def eval_x_nll(
    model: GenTF,
    X_gpu: torch.Tensor,
    idx_np: np.ndarray,
    perms_t: List[torch.Tensor],
    tok: LosslessTokenizer,
    batch_size: int,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    """Return average per-row total NLL(x) = -sum_j log P(x_j | x_<j) in nats (float32)."""
    model.eval()
    device = X_gpu.device
    idx_all = torch.from_numpy(idx_np).long().to(device)
    n = len(idx_np)
    nll_sum = np.zeros(n, dtype=np.float64)
    for perm_t in perms_t:
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b_idx = idx_all[start:end]
            in_tok, cs, ns, tgt = build_batch_x_only(X_gpu, b_idx, perm_t, tok.BOS_ID, tok.BOS_SLOT)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(in_tok, cs, ns)
            loss_tok = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                tgt.reshape(-1),
                reduction="none",
            ).view(end - start, -1)
            nll_sum[start:end] += loss_tok.sum(dim=1).cpu().numpy()
    return (nll_sum / len(perms_t)).astype(np.float32)


@torch.no_grad()
def score_gen_and_disc(
    model: GenTF,
    X_gpu: torch.Tensor,
    idx_np: np.ndarray,
    perms_t: List[torch.Tensor],
    tok: LosslessTokenizer,
    batch_size: int,
    amp_dtype: torch.dtype,
    prior_logit: float,
    return_per_perm: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray] | None, List[np.ndarray] | None]:
    """
    Exact multi-permutation Bayes generative LLR & discriminative logit:
      LLR_gen(x; pi) = prior_logit + [log P(x|y=1; pi) - log P(x|y=0; pi)]
      logit_disc(x; pi) = logit(y=1 | x; pi) - logit(y=0 | x; pi)
    Accumulated strictly in float32 to eliminate bf16 rounding error across 42 slots.
    """
    model.eval()
    device = X_gpu.device
    idx_all = torch.from_numpy(idx_np).long().to(device)
    n = len(idx_np)
    K = len(perms_t)

    gen_accum = np.zeros(n, dtype=np.float64)
    disc_accum = np.zeros(n, dtype=np.float64)
    gen_list = [] if return_per_perm else None
    disc_list = [] if return_per_perm else None

    for perm_t in perms_t:
        g_p = np.empty(n, dtype=np.float32)
        d_p = np.empty(n, dtype=np.float32)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            B = end - start
            b_idx = idx_all[start:end]

            # 1) y-first with Y=NO
            y0 = torch.full((B,), tok.Y_NO_ID, dtype=torch.long, device=device)
            in0, cs, ns, tgt0 = build_batch_y_first(X_gpu, b_idx, y0, perm_t, tok.BOS_ID, tok.BOS_SLOT, tok.Y_SLOT)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lg0 = model(in0, cs, ns)
            # Only feature positions 1..M (skip pos 0 which predicts Y from BOS)
            lp0 = -F.cross_entropy(
                lg0[:, 1:, :].float().reshape(-1, lg0.size(-1)),
                tgt0[:, 1:].reshape(-1),
                reduction="none",
            ).view(B, -1).sum(dim=1)

            # 2) y-first with Y=YES
            y1 = torch.full((B,), tok.Y_YES_ID, dtype=torch.long, device=device)
            in1, _, _, tgt1 = build_batch_y_first(X_gpu, b_idx, y1, perm_t, tok.BOS_ID, tok.BOS_SLOT, tok.Y_SLOT)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lg1 = model(in1, cs, ns)
            lp1 = -F.cross_entropy(
                lg1[:, 1:, :].float().reshape(-1, lg1.size(-1)),
                tgt1[:, 1:].reshape(-1),
                reduction="none",
            ).view(B, -1).sum(dim=1)

            g_p[start:end] = (prior_logit + (lp1 - lp0)).cpu().numpy()

            # 3) y-last discriminative
            ind, csd, nsd, _ = build_batch_y_last(X_gpu, b_idx, y0, perm_t, tok.BOS_ID, tok.BOS_SLOT, tok.Y_SLOT)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lgd = model(ind, csd, nsd)
            y_logits = lgd[:, -1, :].float()
            d_p[start:end] = (y_logits[:, tok.Y_YES_ID] - y_logits[:, tok.Y_NO_ID]).cpu().numpy()

        gen_accum += g_p
        disc_accum += d_p
        if return_per_perm:
            gen_list.append(g_p)
            disc_list.append(d_p)

    return (
        (gen_accum / K).astype(np.float32),
        (disc_accum / K).astype(np.float32),
        gen_list,
        disc_list,
    )


def nested_blend_1d(
    anchor: np.ndarray,
    cand: np.ndarray,
    y: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    use_probit: bool = True,
    w_grid: np.ndarray | None = None,
) -> Dict:
    if w_grid is None:
        w_grid = np.concatenate([np.linspace(0.0, 0.15, 31), np.linspace(0.16, 0.60, 23)])
    a = to_probit(anchor) if use_probit else anchor.astype(np.float64)
    c = to_probit(cand) if use_probit else cand.astype(np.float64)
    if not use_probit:
        a = (a - a.mean()) / (a.std() + 1e-12)
        c = (c - c.mean()) / (c.std() + 1e-12)

    oof_blend = np.empty_like(a)
    ws = []
    folds_won = 0
    for tr_i, va_i in folds:
        best_w, best_auc = 0.0, -1.0
        for w in w_grid:
            auc = roc_auc_score(y[tr_i], (1.0 - w) * a[tr_i] + w * c[tr_i])
            if auc > best_auc:
                best_auc, best_w = auc, float(w)
        ws.append(best_w)
        oof_blend[va_i] = (1.0 - best_w) * a[va_i] + best_w * c[va_i]
        if roc_auc_score(y[va_i], oof_blend[va_i]) > roc_auc_score(y[va_i], a[va_i]):
            folds_won += 1

    base_auc = roc_auc_score(y, a)
    blend_auc = roc_auc_score(y, oof_blend)
    corr = float(np.corrcoef(rankdata(anchor), rankdata(cand))[0, 1])
    return {
        "base_auc": float(base_auc),
        "blend_auc": float(blend_auc),
        "delta_auc": float(blend_auc - base_auc),
        "mean_w": float(np.mean(ws)),
        "fold_ws": [round(w, 4) for w in ws],
        "folds_won": int(folds_won),
        "rank_corr": corr,
    }


def load_part4_oof() -> np.ndarray | None:
    p = DATA_DIR / "nb_out_d19" / "attrition-can-catboost-confirm-a-glm-shift" / "oof.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    if "Part4_v35" in df.columns:
        return df["Part4_v35"].to_numpy(dtype=np.float64)
    for col in reversed(df.columns):
        if col.lower() not in ("id", "target", "attrition", "fold"):
            return df[col].to_numpy(dtype=np.float64)
    return None


def make_cosine_lr(optimizer, step: int, total_steps: int, base_lr: float, min_lr_ratio: float = 0.05, warmup_ratio: float = 0.05) -> float:
    warm = max(1, int(total_steps * warmup_ratio))
    if step < warm:
        lr = base_lr * (step + 1) / warm
    else:
        prog = (step - warm) / max(1, total_steps - warm)
        lr = base_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def main() -> None:
    t0_all = time.time()
    set_seed(SEED)
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[GenTF] Device: {gpu_name} | AMP dtype: {amp_dtype}", flush=True)

    # 1) Load & tokenize
    print("[GenTF] Loading train, test, orig_2026...", flush=True)
    tr = pd.read_csv(DATA_DIR / "train.csv")
    te = pd.read_csv(DATA_DIR / "test.csv")
    og = pd.read_csv(DATA_DIR / "original_2026" / "employee_attrition_hr_2026.csv")
    y_tr = (tr["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int64)
    y_og = (og["attrition"].astype(str) == "Yes").to_numpy(dtype=np.int64)
    tok = LosslessTokenizer(tr, te, og)
    print(
        f"[GenTF] Tokenized {len(tok.X_all):,} rows | M={tok.M} lossless slots | "
        f"V={tok.V} disjoint tokens | mi_digits={tok.mi_digits} | "
        f"VRAM={tok.X_all.nbytes / 1e6:.1f} MB",
        flush=True,
    )

    X_gpu = torch.from_numpy(tok.X_all).to(device)  # int16 on GPU
    n_tr, n_te, n_og = tok.n_tr, tok.n_te, tok.n_og
    n_all = len(tok.X_all)
    te_start = n_tr
    og_start = n_tr + n_te

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(n_tr), y_tr))

    # 2) Phase 0: Throughput benchmark on RTX 4050
    if VARIANT == "base":
        cfg = dict(d_model=256, n_layers=8, n_heads=8, d_ff=768, dropout=0.05)
        bench_batches = (256, 512)
        best_bs = 256
        vram_cap_gb = 5.2
    else:
        cfg = dict(d_model=192, n_layers=6, n_heads=6, d_ff=512, dropout=0.05)
        bench_batches = (512, 1024)
        best_bs = 512
        vram_cap_gb = 4.8
    bench_model = GenTF(tok.V, tok.N_SLOTS, tok.slot_mask, **cfg).to(device)
    n_params = sum(p.numel() for p in bench_model.parameters())
    print(f"[GenTF] {DISPLAY_NAME} params: {n_params:,} ({cfg})", flush=True)

    sec_per_sample_train = 1e-4
    perm_t = torch.from_numpy(tok.cols_to_slot_perm(tok.orders_cols["orig_native"])).long().to(device)
    for bs in bench_batches:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            opt = torch.optim.AdamW(bench_model.parameters(), lr=1e-3)
            # warmup
            for _ in range(5):
                b_idx = torch.randint(0, n_all, (bs,), device=device)
                y_tok = torch.full((bs,), tok.Y_NO_ID, dtype=torch.long, device=device)
                it, cs, ns, tg = build_batch_y_first(X_gpu, b_idx, y_tok, perm_t, tok.BOS_ID, tok.BOS_SLOT, tok.Y_SLOT)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    lg = bench_model(it, cs, ns)
                    loss = F.cross_entropy(lg.reshape(-1, tok.V), tg.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            tb = time.time()
            n_steps = 40
            for _ in range(n_steps):
                b_idx = torch.randint(0, n_all, (bs,), device=device)
                y_tok = torch.full((bs,), tok.Y_NO_ID, dtype=torch.long, device=device)
                it, cs, ns, tg = build_batch_y_first(X_gpu, b_idx, y_tok, perm_t, tok.BOS_ID, tok.BOS_SLOT, tok.Y_SLOT)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    lg = bench_model(it, cs, ns)
                    loss = F.cross_entropy(lg.reshape(-1, tok.V), tg.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            dt = time.time() - tb
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            sps = (n_steps * bs) / dt
            print(f"[Bench] bs={bs:4d} | {sps:,.0f} rows/s | peak VRAM={peak_gb:.2f} GB", flush=True)
            if peak_gb < vram_cap_gb:
                best_bs = bs
                sec_per_sample_train = 1.0 / sps
        except RuntimeError as e:
            print(f"[Bench] bs={bs} OOM/err: {e}", flush=True)
            torch.cuda.empty_cache()

    del bench_model, opt
    torch.cuda.empty_cache()

    # Auto-calibrate epochs for ~38 min total
    pre_ep_sec = n_all * sec_per_sample_train
    ft_ep_sec = (0.8 * n_tr + n_og) * sec_per_sample_train
    pre_budget_sec = (18.0 * 60.0) if VARIANT == "base" else (8.0 * 60.0)
    ft_budget_sec = (8.0 * 60.0) if VARIANT == "base" else (4.0 * 60.0)
    pre_epochs = int(np.clip(round(pre_budget_sec / max(pre_ep_sec, 1.0)), 8 if VARIANT == "base" else 6, 18))
    # Reserve ~5 min per fold (train + val + final TTA)
    ft_epochs = int(np.clip(round(ft_budget_sec / max(ft_ep_sec, 1.0)), 6, 12))
    k_tta = 6 if ft_ep_sec > 35 else 8
    eval_bs = best_bs * 2
    print(
        f"[Budget] bs={best_bs}, eval_bs={eval_bs} | pre_ep={pre_ep_sec:.1f}s -> {pre_epochs} ep | "
        f"ft_ep={ft_ep_sec:.1f}s -> {ft_epochs} ep/fold | K_tta={k_tta}",
        flush=True,
    )

    # 3) Phase 1: Column-Order Perplexity Probe
    print("\n=== Phase 1: Column-Order Perplexity Probe (GenTF-Tiny, 160k/40k, 2 ep) ===", flush=True)
    probe_results: Dict[str, Dict] = {}
    rng_probe = np.random.default_rng(SEED)
    perm_rows = rng_probe.permutation(n_tr)
    p_tr_idx = torch.from_numpy(perm_rows[:160_000]).long().to(device)
    p_va_idx = perm_rows[160_000:200_000]
    for oname, ocols in tok.orders_cols.items():
        set_seed(SEED)
        t_p = time.time()
        pm = GenTF(tok.V, tok.N_SLOTS, tok.slot_mask, d_model=128, n_layers=3, n_heads=4, d_ff=384, dropout=0.05).to(device)
        popt = torch.optim.AdamW(pm.parameters(), lr=2.5e-3, weight_decay=0.02, betas=(0.9, 0.95))
        operm_t = torch.from_numpy(tok.cols_to_slot_perm(ocols)).long().to(device)
        p_steps = 2 * math.ceil(len(p_tr_idx) / best_bs)
        step = 0
        for ep in range(2):
            shuf = p_tr_idx[torch.randperm(len(p_tr_idx), device=device)]
            for s in range(0, len(shuf), best_bs):
                make_cosine_lr(popt, step, p_steps, 2.5e-3)
                it, cs, ns, tg = build_batch_x_only(X_gpu, shuf[s:s + best_bs], operm_t, tok.BOS_ID, tok.BOS_SLOT)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    lg = pm(it, cs, ns)
                    loss = F.cross_entropy(lg.reshape(-1, tok.V), tg.reshape(-1))
                popt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                popt.step()
                step += 1
        nlls = eval_x_nll(pm, X_gpu, p_va_idx, [operm_t], tok, eval_bs, amp_dtype)
        mean_nats = float(nlls.mean())
        mean_bits = mean_nats / math.log(2.0)
        probe_results[oname] = {"nats_per_row": round(mean_nats, 5), "bits_per_row": round(mean_bits, 5), "sec": round(time.time() - t_p, 1)}
        print(f"  {oname:18s}: {mean_nats:.5f} nats/row ({mean_bits:.4f} bits/row) [{probe_results[oname]['sec']:.1f}s]", flush=True)
        del pm, popt
        torch.cuda.empty_cache()

    best_order_name = min(probe_results, key=lambda k: probe_results[k]["nats_per_row"])
    best_order_perm = tok.cols_to_slot_perm(tok.orders_cols[best_order_name])
    print(f"[Probe] Lowest-NLL order: {best_order_name}", flush=True)

    # Fixed diverse TTA permutations (always starts with best_order, orig_native, train_native, importance_desc, train_reverse)
    tta_perm_names: List[str] = []
    tta_perms_np: List[np.ndarray] = []
    for nm in [best_order_name, "orig_native", "train_native", "importance_desc", "train_reverse"]:
        if nm not in tta_perm_names:
            tta_perm_names.append(nm)
            tta_perms_np.append(tok.cols_to_slot_perm(tok.orders_cols[nm]))
    rng_tta = np.random.default_rng(12345)
    while len(tta_perms_np) < k_tta:
        tta_perm_names.append(f"rand_{len(tta_perms_np)}")
        tta_perms_np.append(tok.random_slot_perm(rng_tta))
    tta_perms_t = [torch.from_numpy(p).long().to(device) for p in tta_perms_np]
    val_fast_perms_t = tta_perms_t[:2]  # Fast 2-perm validation per epoch
    nll_perms_t = tta_perms_t[:4]

    # 4) Phase 2: Stage A Transductive Unsupervised Pretraining (1M X-only rows)
    pre_ckpt = MODELS_DIR / f"{TAG}_pretrain.pt"
    nll_oof_path = MODELS_DIR / f"oof_{TAG}_nll.npy"
    nll_te_path = MODELS_DIR / f"test_{TAG}_nll.npy"
    pre_history: List[Dict] = []

    if pre_ckpt.exists() and nll_oof_path.exists() and nll_te_path.exists():
        print(f"\n=== Phase 2: Found existing {pre_ckpt.name} & NLL arrays, skipping pretrain ===", flush=True)
    else:
        print(f"\n=== Phase 2: Stage A Transductive Pretraining ({n_all:,} X-only rows, {pre_epochs} ep) ===", flush=True)
        set_seed(SEED)
        model = GenTF(tok.V, tok.N_SLOTS, tok.slot_mask, **cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=0.02, betas=(0.9, 0.95))
        all_idx_gpu = torch.arange(n_all, device=device)
        rng_pre = np.random.default_rng(SEED + 100)
        best_order_t = torch.from_numpy(best_order_perm).long().to(device)
        total_steps = pre_epochs * math.ceil(n_all / best_bs)
        step = 0
        for ep in range(1, pre_epochs + 1):
            t_ep = time.time()
            model.train()
            shuf = all_idx_gpu[torch.randperm(n_all, device=device)]
            loss_sum = 0.0
            n_bat = 0
            for s in range(0, n_all, best_bs):
                lr = make_cosine_lr(opt, step, total_steps, 1.8e-3, min_lr_ratio=0.05, warmup_ratio=0.05)
                if rng_pre.random() < 0.25:
                    pt = best_order_t
                else:
                    pt = torch.from_numpy(tok.random_slot_perm(rng_pre)).long().to(device)
                it, cs, ns, tg = build_batch_x_only(X_gpu, shuf[s:s + best_bs], pt, tok.BOS_ID, tok.BOS_SLOT)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    lg = model(it, cs, ns)
                    loss = F.cross_entropy(lg.reshape(-1, tok.V), tg.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_sum += float(loss.item())
                n_bat += 1
                step += 1
            mean_loss = loss_sum / n_bat
            dt = time.time() - t_ep
            pre_history.append({"epoch": ep, "loss_per_tok": round(mean_loss, 5), "nats_per_row": round(mean_loss * tok.M, 4), "sec": round(dt, 1)})
            print(f"  [Pre ep {ep:02d}/{pre_epochs}] tok_nll={mean_loss:.5f} | row_nll={mean_loss * tok.M:.4f} | lr={lr:.2e} | {dt:.1f}s", flush=True)

        torch.save(model.state_dict(), pre_ckpt)
        print("[Phase 2] Computing unsupervised row perplexity NLL(x) (K=4)...", flush=True)
        tr_nll = eval_x_nll(model, X_gpu, np.arange(n_tr), nll_perms_t, tok, eval_bs, amp_dtype)
        te_nll = eval_x_nll(model, X_gpu, np.arange(te_start, te_start + n_te), nll_perms_t, tok, eval_bs, amp_dtype)
        np.save(nll_oof_path, tr_nll)
        np.save(nll_te_path, te_nll)
        print(f"  NLL(x) train mean={tr_nll.mean():.4f} std={tr_nll.std():.4f} | test mean={te_nll.mean():.4f} std={te_nll.std():.4f}", flush=True)
        del model, opt
        torch.cuda.empty_cache()

    # 5) Phase 3: Stage B 5-Fold Dual-Mode Fine-Tuning
    print(f"\n=== Phase 3: Stage B 5-Fold Dual-Mode Fine-Tuning ({ft_epochs} ep/fold, K_tta={k_tta}) ===", flush=True)
    pre_state = torch.load(pre_ckpt, map_location="cpu", weights_only=True)

    oof_gen_p = MODELS_DIR / f"oof_{TAG}_gen.npy"
    oof_disc_p = MODELS_DIR / f"oof_{TAG}_disc.npy"
    test_gen_p = MODELS_DIR / f"test_{TAG}_gen.npy"
    test_disc_p = MODELS_DIR / f"test_{TAG}_disc.npy"

    oof_gen = np.zeros(n_tr, dtype=np.float32)
    oof_disc = np.zeros(n_tr, dtype=np.float32)
    test_gen = np.zeros(n_te, dtype=np.float32)
    test_disc = np.zeros(n_te, dtype=np.float32)

    og_idx_np = np.arange(og_start, og_start + n_og)
    te_idx_np = np.arange(te_start, te_start + n_te)
    y_all_tok_np = np.full(n_all, tok.Y_NO_ID, dtype=np.int64)
    y_all_tok_np[:n_tr] = np.where(y_tr == 1, tok.Y_YES_ID, tok.Y_NO_ID)
    y_all_tok_np[og_start:] = np.where(y_og == 1, tok.Y_YES_ID, tok.Y_NO_ID)
    y_all_tok_gpu = torch.from_numpy(y_all_tok_np).long().to(device)

    fold_metrics: List[Dict] = []
    tta_curve_fold0: List[Dict] = []
    best_order_t = torch.from_numpy(best_order_perm).long().to(device)

    for f, (tr_i, va_i) in enumerate(folds):
        f_oof_g = MODELS_DIR / f"_tmp_{TAG}_f{f}_oof_g.npy"
        f_oof_d = MODELS_DIR / f"_tmp_{TAG}_f{f}_oof_d.npy"
        f_te_g = MODELS_DIR / f"_tmp_{TAG}_f{f}_te_g.npy"
        f_te_d = MODELS_DIR / f"_tmp_{TAG}_f{f}_te_d.npy"
        if f_oof_g.exists() and f_oof_d.exists() and f_te_g.exists() and f_te_d.exists():
            og_f = np.load(f_oof_g)
            od_f = np.load(f_oof_d)
            if len(og_f) == len(va_i) and np.isfinite(og_f).all() and np.isfinite(od_f).all():
                oof_gen[va_i] = og_f
                oof_disc[va_i] = od_f
                test_gen += np.load(f_te_g) / N_FOLDS
                test_disc += np.load(f_te_d) / N_FOLDS
                ag = roc_auc_score(y_tr[va_i], og_f)
                ad = roc_auc_score(y_tr[va_i], od_f)
                aj = roc_auc_score(y_tr[va_i], 0.5 * to_probit(og_f) + 0.5 * to_probit(od_f))
                print(f"  [Fold {f}] Resumed cached predictions: gen={ag:.6f} disc={ad:.6f} joint50={aj:.6f}", flush=True)
                fold_metrics.append({"fold": f, "resumed": True, "auc_gen": round(ag, 6), "auc_disc": round(ad, 6), "auc_joint50": round(aj, 6)})
                continue

        t_f = time.time()
        set_seed(SEED + f)
        model = GenTF(tok.V, tok.N_SLOTS, tok.slot_mask, **cfg).to(device)
        model.load_state_dict(pre_state)
        set_dropout(model, 0.10)  # Stronger regularization to prevent epoch-2 overfit

        fit_idx_np = np.concatenate([tr_i, og_idx_np])
        fit_idx_gpu = torch.from_numpy(fit_idx_np).long().to(device)
        y_fit_rate = float((y_all_tok_np[fit_idx_np] == tok.Y_YES_ID).mean())
        prior_logit = float(logit(y_fit_rate))

        # Use slightly lower LR than pretrain since weights are already strong
        base_lr = 6e-4
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.04, betas=(0.9, 0.95))
        total_steps = ft_epochs * math.ceil(len(fit_idx_np) / best_bs)
        rng_f = np.random.default_rng(SEED + 1000 + f)

        best_score = -1.0
        best_ep = 0
        best_state = None
        step = 0
        patience = 3
        bad_eps = 0

        for ep in range(1, ft_epochs + 1):
            t_ep = time.time()
            model.train()
            shuf = fit_idx_gpu[torch.randperm(len(fit_idx_gpu), device=device)]
            lg_sum, ld_sum, nb = 0.0, 0.0, 0
            for s in range(0, len(shuf), best_bs):
                lr = make_cosine_lr(opt, step, total_steps, base_lr, min_lr_ratio=0.05, warmup_ratio=0.08)
                b_idx = shuf[s:s + best_bs]
                y_tok = y_all_tok_gpu.index_select(0, b_idx)
                pt = best_order_t if (rng_f.random() < 0.20) else torch.from_numpy(tok.random_slot_perm(rng_f)).long().to(device)

                # Mild token dropout (1.5%) only on feature inputs? Skip to keep exact Bayes calibration.
                if (step % 2) == 0:
                    # y-first pure generative Bayes mode
                    it, cs, ns, tg = build_batch_y_first(X_gpu, b_idx, y_tok, pt, tok.BOS_ID, tok.BOS_SLOT, tok.Y_SLOT)
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits = model(it, cs, ns)
                        loss_y = F.cross_entropy(logits[:, 0, :], tg[:, 0])
                        loss_x = F.cross_entropy(logits[:, 1:, :].reshape(-1, tok.V), tg[:, 1:].reshape(-1))
                        loss = loss_x + 0.05 * loss_y
                    lg_sum += float(loss_x.item())
                else:
                    # y-last discriminative mode + light auxiliary generative term
                    it, cs, ns, tg = build_batch_y_last(X_gpu, b_idx, y_tok, pt, tok.BOS_ID, tok.BOS_SLOT, tok.Y_SLOT)
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits = model(it, cs, ns)
                        loss_x = F.cross_entropy(logits[:, :-1, :].reshape(-1, tok.V), tg[:, :-1].reshape(-1))
                        loss_y = F.cross_entropy(logits[:, -1, :], tg[:, -1])
                        loss = 1.0 * loss_y + 0.25 * loss_x
                    ld_sum += float(loss_y.item())

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                nb += 1
                step += 1

            # Fast 2-perm validation
            vg, vd, _, _ = score_gen_and_disc(model, X_gpu, va_i, val_fast_perms_t, tok, eval_bs, amp_dtype, prior_logit)
            ag = roc_auc_score(y_tr[va_i], vg)
            ad = roc_auc_score(y_tr[va_i], vd)
            aj = roc_auc_score(y_tr[va_i], 0.5 * to_probit(vg) + 0.5 * to_probit(vd))
            dt = time.time() - t_ep
            mark = ""
            if aj > best_score + 1e-6:
                best_score = aj
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_eps = 0
                mark = " *"
            else:
                bad_eps += 1
            print(
                f"  [F{f} ep {ep:02d}/{ft_epochs}] lx={lg_sum/max(1,nb//2):.4f} ly={ld_sum/max(1,nb//2):.4f} | "
                f"val(K=2) gen={ag:.6f} disc={ad:.6f} j50={aj:.6f} | {dt:.1f}s{mark}",
                flush=True,
            )
            if bad_eps >= patience:
                print(f"  [F{f}] Early stopping at ep {ep} (best ep {best_ep}, j50={best_score:.6f})", flush=True)
                break

        # Full K-perm TTA scoring with best checkpoint
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        fg_oof, fd_oof, gl, dl = score_gen_and_disc(
            model, X_gpu, va_i, tta_perms_t, tok, eval_bs, amp_dtype, prior_logit, return_per_perm=(f == 0)
        )
        fg_te, fd_te, _, _ = score_gen_and_disc(
            model, X_gpu, te_idx_np, tta_perms_t, tok, eval_bs, amp_dtype, prior_logit, return_per_perm=False
        )
        oof_gen[va_i] = fg_oof
        oof_disc[va_i] = fd_oof
        test_gen += fg_te / N_FOLDS
        test_disc += fd_te / N_FOLDS

        np.save(f_oof_g, fg_oof)
        np.save(f_oof_d, fd_oof)
        np.save(f_te_g, fg_te)
        np.save(f_te_d, fd_te)

        ag = roc_auc_score(y_tr[va_i], fg_oof)
        ad = roc_auc_score(y_tr[va_i], fd_oof)
        aj = roc_auc_score(y_tr[va_i], 0.5 * to_probit(fg_oof) + 0.5 * to_probit(fd_oof))
        f_sec = time.time() - t_f
        print(f"  [Fold {f} DONE] best_ep={best_ep} | K={k_tta} TTA: gen={ag:.6f} disc={ad:.6f} j50={aj:.6f} | {f_sec/60:.1f} min", flush=True)
        fold_metrics.append({
            "fold": f, "best_ep": best_ep, "auc_gen": round(ag, 6),
            "auc_disc": round(ad, 6), "auc_joint50": round(aj, 6), "sec": round(f_sec, 1),
        })

        if f == 0 and gl is not None and dl is not None:
            print("  [Fold 0 TTA curve]:", flush=True)
            cg = np.zeros_like(fg_oof, dtype=np.float64)
            cd = np.zeros_like(fd_oof, dtype=np.float64)
            for ki in range(k_tta):
                cg += gl[ki]
                cd += dl[ki]
                k_ag = roc_auc_score(y_tr[va_i], cg / (ki + 1))
                k_ad = roc_auc_score(y_tr[va_i], cd / (ki + 1))
                tta_curve_fold0.append({"k": ki + 1, "perm_added": tta_perm_names[ki], "auc_gen": round(k_ag, 6), "auc_disc": round(k_ad, 6)})
                print(f"    K={ki+1} (+{tta_perm_names[ki]:15s}): gen={k_ag:.6f} disc={k_ad:.6f}", flush=True)

        del model, opt, best_state
        torch.cuda.empty_cache()

    # Save final OOF & test arrays (probabilities via expit for compatibility, plus raw logits? Save raw logits? Let's save raw logits AND calibrated joint!)
    np.save(oof_gen_p, oof_gen)
    np.save(oof_disc_p, oof_disc)
    np.save(test_gen_p, test_gen)
    np.save(test_disc_p, test_disc)

    # Optimal nested probit blend of gen + disc
    gd_res = nested_blend_1d(oof_disc, oof_gen, y_tr, folds, use_probit=True, w_grid=np.linspace(0.0, 1.0, 101))
    w_gen = gd_res["mean_w"]
    oof_joint = ((1.0 - w_gen) * to_probit(oof_disc) + w_gen * to_probit(oof_gen)).astype(np.float32)
    test_joint = ((1.0 - w_gen) * to_probit(test_disc) + w_gen * to_probit(test_gen)).astype(np.float32)
    np.save(MODELS_DIR / f"oof_{TAG}_joint.npy", oof_joint)
    np.save(MODELS_DIR / f"test_{TAG}_joint.npy", test_joint)

    auc_gen = roc_auc_score(y_tr, oof_gen)
    auc_disc = roc_auc_score(y_tr, oof_disc)
    auc_joint = roc_auc_score(y_tr, oof_joint)
    ll_gen = log_loss(y_tr, np.clip(expit(oof_gen), 1e-6, 1 - 1e-6))
    ll_disc = log_loss(y_tr, np.clip(expit(oof_disc), 1e-6, 1 - 1e-6))
    corr_gd = float(np.corrcoef(rankdata(oof_gen), rankdata(oof_disc))[0, 1])

    print("\n=== Phase 4: Overall 5-Fold OOF & adds_anything ===", flush=True)
    print(f"  {TAG}_gen  (Bayes LLR): AUC={auc_gen:.6f} | LogLoss={ll_gen:.5f}", flush=True)
    print(f"  {TAG}_disc (y-last)   : AUC={auc_disc:.6f} | LogLoss={ll_disc:.5f}", flush=True)
    print(f"  {TAG}_joint (w_g={w_gen:.2f}): AUC={auc_joint:.6f} | corr(gen,disc)={corr_gd:.5f}", flush=True)

    adds_p4: Dict[str, Dict] = {}
    p4 = load_part4_oof()
    tr_nll = np.load(nll_oof_path)
    if p4 is not None:
        print(f"  Anchor Part4_v35 OOF AUC = {roc_auc_score(y_tr, p4):.6f}", flush=True)
        for nm, arr in [
            (f"{TAG}_gen", oof_gen),
            (f"{TAG}_disc", oof_disc),
            (f"{TAG}_joint", oof_joint),
            ("gentf_nll", tr_nll),
        ]:
            r = nested_blend_1d(p4, arr, y_tr, folds, use_probit=True)
            adds_p4[nm] = r
            print(f"    vs Part4_v35 | {nm:18s}: corr={r['rank_corr']:.5f} w={r['mean_w']:.3f} blend={r['blend_auc']:.6f} dAUC={r['delta_auc']:+.6f} ({r['folds_won']}/5)", flush=True)

    adds_av: Dict[str, Dict] = {}
    av_p = MODELS_DIR / "oof_av_stack.npy"
    if av_p.exists():
        av = np.load(av_p)
        print(f"  Anchor av_stack OOF AUC  = {roc_auc_score(y_tr, av):.6f}", flush=True)
        for nm, arr in [
            (f"{TAG}_gen", oof_gen),
            (f"{TAG}_disc", oof_disc),
            (f"{TAG}_joint", oof_joint),
        ]:
            r = nested_blend_1d(av, arr, y_tr, folds, use_probit=True)
            adds_av[nm] = r
            print(f"    vs av_stack  | {nm:18s}: corr={r['rank_corr']:.5f} w={r['mean_w']:.3f} blend={r['blend_auc']:.6f} dAUC={r['delta_auc']:+.6f} ({r['folds_won']}/5)", flush=True)

    # Also test NLL interaction with Part4_v35 logit (does atypicality dampen confidence?)
    nll_corr_y = float(np.corrcoef(tr_nll, y_tr)[0, 1])
    nll_diag = {"corr_with_y": round(nll_corr_y, 6), "mean": float(tr_nll.mean()), "std": float(tr_nll.std())}
    if p4 is not None:
        r_p4 = y_tr - p4  # note p4 is uniform rank; use sign of probit*nll
        nll_z = (tr_nll - tr_nll.mean()) / tr_nll.std()
        p4_z = to_probit(p4)
        inter_r = nested_blend_1d(p4_z, p4_z * (-nll_z), y_tr, folds, use_probit=False, w_grid=np.linspace(0.0, 0.20, 41))
        nll_diag["corr_with_p4_rank"] = round(float(np.corrcoef(rankdata(tr_nll), rankdata(p4))[0, 1]), 6)
        nll_diag["dampen_interaction_delta_auc"] = round(inter_r["delta_auc"], 6)
        nll_diag["dampen_interaction_w"] = round(inter_r["mean_w"], 4)
        print(f"  NLL(x) diag: corr(y)={nll_corr_y:+.5f}, corr(p4)={nll_diag['corr_with_p4_rank']:+.5f}, dampen dAUC={inter_r['delta_auc']:+.6f} (w={inter_r['mean_w']:.3f})", flush=True)

    total_min = (time.time() - t0_all) / 60.0
    meta = {
        "gpu": gpu_name,
        "amp_dtype": str(amp_dtype),
        "params": n_params,
        "config": cfg,
        "M_slots": tok.M,
        "V_vocab": tok.V,
        "batch_size": best_bs,
        "pre_epochs": pre_epochs,
        "ft_epochs": ft_epochs,
        "k_tta": k_tta,
        "tta_perms": tta_perm_names,
        "probe_results": probe_results,
        "best_order_name": best_order_name,
        "pre_history": pre_history,
        "fold_metrics": fold_metrics,
        "tta_curve_fold0": tta_curve_fold0,
        "overall": {
            "gen_auc": round(auc_gen, 6),
            "gen_ll": round(ll_gen, 5),
            "disc_auc": round(auc_disc, 6),
            "disc_ll": round(ll_disc, 5),
            "joint_auc": round(auc_joint, 6),
            "joint_w_gen": round(w_gen, 4),
            "corr_gen_disc": round(corr_gd, 5),
        },
        "adds_vs_part4_v35": adds_p4,
        "adds_vs_av_stack": adds_av,
        "nll_diag": nll_diag,
        "total_minutes": round(total_min, 2),
        "submissions_made": 0,
    }
    meta_name = "meta_gentf_s6e12.json" if VARIANT == "small" else f"meta_{TAG}_s6e12.json"
    with open(MODELS_DIR / meta_name, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    # Write Markdown report
    lines = [
        f"# Transductive Multi-Order Digit-Level `{DISPLAY_NAME}` Report — `playground-series-s6e12`",
        "",
        f"Canonical split: **`StratifiedKFold(5, shuffle=True, random_state=42)`** (`699,689` rows + `5,000` `orig_2026` augmented inside each train fold).  ",
        f"Hardware: **`{gpu_name}`** (`{amp_dtype}`). Runtime: **`{total_min:.1f} min`**. Params: **`{n_params:,}`** (`M={tok.M}` lossless slots, `V={tok.V}` disjoint tokens, `bs={best_bs}`, `pre_ep={pre_epochs}`, `ft_ep={ft_epochs}`, `K_tta={k_tta}`).  ",
        "**Submissions made:** **0** (all `5/5` daily slots held).",
        "",
        "## 1. Column-Order Perplexity Probe (`GenTF-Tiny`, 160k/40k, 2 ep, X-only)",
        "| Column Order | Val NLL (nats/row) | Val Bits/Row | Time (s) |",
        "|---|---:|---:|---:|",
    ]
    for nm, r in probe_results.items():
        star = " **(best)**" if nm == best_order_name else ""
        lines.append(f"| `{nm}`{star} | `{r['nats_per_row']:.5f}` | `{r['bits_per_row']:.4f}` | {r['sec']:.1f} |")

    lines += [
        "",
        f"## 2. Full 5-Fold OOF Performance (`{DISPLAY_NAME}`)",
        "| Model Variant | OOF AUC | OOF LogLoss | Notes |",
        "|---|---:|---:|---|",
        f"| `{TAG}_gen` | **`{auc_gen:.6f}`** | `{ll_gen:.5f}` | Pure Bayes LLR (`y`-first, `K={k_tta}` perms) |",
        f"| `{TAG}_disc` | **`{auc_disc:.6f}`** | `{ll_disc:.5f}` | Discriminative (`y`-last, `K={k_tta}` perms) |",
        f"| **`{TAG}_joint`** | **`{auc_joint:.6f}`** | — | Nested probit blend (`w_gen={w_gen:.2f}`, `corr={corr_gd:.5f}`) |",
        "",
        "### Per-Fold Breakdown",
        "| Fold | Best Ep | `gen` AUC | `disc` AUC | `joint50` AUC |",
        "|---:|---:|---:|---:|---:|",
    ]
    for fm in fold_metrics:
        lines.append(f"| {fm['fold']} | {fm.get('best_ep', '-')} | `{fm['auc_gen']:.6f}` | `{fm['auc_disc']:.6f}` | `{fm['auc_joint50']:.6f}` |")

    if tta_curve_fold0:
        lines += [
            "",
            "### Multi-Permutation TTA Curve (Fold 0)",
            "| `K` | Added Permutation | `gen` AUC | `disc` AUC |",
            "|---:|---|---:|---:|",
        ]
        for tc in tta_curve_fold0:
            lines.append(f"| {tc['k']} | `{tc['perm_added']}` | `{tc['auc_gen']:.6f}` | `{tc['auc_disc']:.6f}` |")

    if adds_p4:
        lines += [
            "",
            "## 3. Strictly Nested `adds_anything` vs `Part4_v35` (`0.837823` OOF SOTA)",
            "| Candidate | Rank Corr | Nested `w` | Blend AUC | Δ AUC | Folds Won |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for nm, r in adds_p4.items():
            lines.append(f"| `{nm}` | `{r['rank_corr']:.5f}` | `{r['mean_w']:.3f}` | `{r['blend_auc']:.6f}` | **`{r['delta_auc']:+.6f}`** | {r['folds_won']}/5 |")

    if adds_av:
        lines += [
            "",
            "## 4. Strictly Nested `adds_anything` vs Own `av_stack` (`0.836618` OOF)",
            "| Candidate | Rank Corr | Nested `w` | Blend AUC | Δ AUC | Folds Won |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for nm, r in adds_av.items():
            lines.append(f"| `{nm}` | `{r['rank_corr']:.5f}` | `{r['mean_w']:.3f}` | `{r['blend_auc']:.6f}` | **`{r['delta_auc']:+.6f}`** | {r['folds_won']}/5 |")

    lines += [
        "",
        "## 5. Unsupervised Row Perplexity `NLL(x)` Diagnostic",
        f"- Mean = `{nll_diag['mean']:.4f}` nats/row (std `{nll_diag['std']:.4f}`), `corr(y) = {nll_diag['corr_with_y']:+.5f}`"
        + (f", `corr(Part4_v35) = {nll_diag['corr_with_p4_rank']:+.5f}`, dampen interaction `Δ AUC = {nll_diag['dampen_interaction_delta_auc']:+.6f}` (`w={nll_diag['dampen_interaction_w']:.3f}`)." if "corr_with_p4_rank" in nll_diag else "."),
    ]
    report_name = "gentf_s6e12_report.md" if VARIANT == "small" else f"{TAG}_s6e12_report.md"
    (REPORTS_DIR / report_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[GenTF] ALL DONE in {total_min:.1f} min! Report -> {REPORTS_DIR / report_name}", flush=True)


if __name__ == "__main__":
    main()
