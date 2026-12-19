"""Custom PyTorch Tabular Deep Learning for S6E12 (`akhil vydyula`).

Architecture: `TokDCNResNet`
  - Discrete Token Embeddings for all 27 exact raw tokens + `mi_lead3` (28 vocabularies,
    fit strictly inside each training fold with `min_freq` -> `<UNK>` index 0).
  - PLR / Periodic Numeric Embeddings (Gorishniy et al., NeurIPS 2022) for the 20 raw numerics
    standardized strictly inside each training fold (learnable frequencies + sin/cos + linear + SiLU).
  - Parallel DCNv2 low-rank CrossNet (3 layers) + Pre-Norm ResNet-MLP (2 blocks).
  - TabM-style k-head averaged output (`k=4` independent heads trained jointly with mean per-head BCE).

Training loop:
  - Full GPU-resident tensor batching (zero DataLoader overhead; ~110 MB VRAM for 560k rows).
  - AdamW, 1-epoch linear warmup + cosine annealing LR, gradient clipping, AMP fp16 (on CUDA).
  - Optional light label smoothing (ablatable on fold 0).
  - Early stopping on validation ROC AUC with best-weight restoration.
"""

from __future__ import annotations

import gc
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score

from av_features import RAW_NUM_COLS, FeatureStore


def _emb_dim(vocab_size: int) -> int:
    if vocab_size <= 5:
        return 4
    if vocab_size <= 25:
        return 6
    if vocab_size <= 120:
        return 8
    if vocab_size <= 400:
        return 10
    return 12


class PeriodicNumericEncoder(nn.Module):
    """Per-feature learnable Fourier (PLR) embedding: x -> [sin(2*pi*c*x), cos(2*pi*c*x)] -> Linear -> SiLU."""

    def __init__(self, n_num: int, n_freqs: int = 8, d_out: int = 8, sigma: float = 0.25) -> None:
        super().__init__()
        self.n_num = n_num
        self.n_freqs = n_freqs
        self.freqs = nn.Parameter(torch.randn(n_num, n_freqs) * sigma)
        # Per-feature linear projection (2 * n_freqs -> d_out) via batched matmul
        self.weight = nn.Parameter(torch.empty(n_num, 2 * n_freqs, d_out))
        self.bias = nn.Parameter(torch.zeros(n_num, d_out))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.out_dim = n_num * d_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_num)
        v = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)  # (B, n_num, n_freqs)
        sc = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)           # (B, n_num, 2*n_freqs)
        h = torch.einsum("bnf,nfd->bnd", sc, self.weight) + self.bias.unsqueeze(0)
        return F.silu(h).reshape(x.size(0), -1)


class CrossNetV2(nn.Module):
    """Low-rank DCNv2 cross network: x_{l+1} = x_0 * (U (V^T x_l) + b) + x_l."""

    def __init__(self, d_in: int, n_layers: int = 3, rank: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.v = nn.ModuleList([nn.Linear(d_in, rank, bias=False) for _ in range(n_layers)])
        self.u = nn.ModuleList([nn.Linear(rank, d_in, bias=True) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_in) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for vl, ul, nl in zip(self.v, self.u, self.norms):
            cross = ul(self.drop(vl(x)))
            x = nl(x + x0 * cross)
        return x


class ResBlock(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_hidden, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(F.silu(self.fc1(self.norm(x))))
        h = self.drop2(self.fc2(h))
        return x + h


class TokDCNResNet(nn.Module):
    """Token-Embedding + PLR + parallel DCNv2 + ResNet-MLP + k-head TabM-style average head."""

    def __init__(
        self,
        vocab_sizes: list[int],
        n_num: int,
        n_freqs: int = 8,
        d_plr: int = 8,
        d_hidden: int = 256,
        n_cross: int = 3,
        n_res: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(vs, _emb_dim(vs)) for vs in vocab_sizes])
        for emb in self.embs:
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        tok_dim = sum(e.embedding_dim for e in self.embs)

        self.plr = PeriodicNumericEncoder(n_num=n_num, n_freqs=n_freqs, d_out=d_plr, sigma=0.25)
        in_dim = tok_dim + self.plr.out_dim + n_num  # also keep direct standardized numeric skip

        self.in_norm = nn.LayerNorm(in_dim)
        self.in_drop = nn.Dropout(0.10)
        self.in_proj = nn.Linear(in_dim, d_hidden)

        self.dcn = CrossNetV2(d_hidden, n_layers=n_cross, rank=32, dropout=dropout * 0.5)
        self.res = nn.Sequential(*[ResBlock(d_hidden, d_hidden * 2, dropout=dropout) for _ in range(n_res)])

        self.out_norm = nn.LayerNorm(d_hidden * 2)
        self.out_drop = nn.Dropout(dropout)
        # TabM-style k-head output + additive linear token shortcut (improves calibration on discrete S6E12)
        self.heads = nn.Linear(d_hidden * 2, n_heads)
        self.lin_embs = nn.ModuleList([nn.Embedding(vs, 1) for vs in vocab_sizes])
        for le in self.lin_embs:
            nn.init.zeros_(le.weight)
        self.lin_num = nn.Linear(n_num, 1, bias=False)
        nn.init.zeros_(self.lin_num.weight)
        self.n_heads = n_heads

    def forward(self, x_tok: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        """Returns (B, n_heads) logits."""
        e_list = [emb(x_tok[:, i]) for i, emb in enumerate(self.embs)]
        p = self.plr(x_num)
        x = torch.cat(e_list + [p, x_num], dim=-1)
        x = self.in_proj(self.in_drop(self.in_norm(x)))

        h_dcn = self.dcn(x)
        h_res = self.res(x)
        h = self.out_drop(self.out_norm(torch.cat([h_dcn, h_res], dim=-1)))
        head_logits = self.heads(h)  # (B, k)

        # Wide linear additive residual (exact-token GAM shortcut)
        lin = self.lin_num(x_num)
        for i, le in enumerate(self.lin_embs):
            lin = lin + le(x_tok[:, i])
        return head_logits + lin  # broadcast across k heads


def _prepare_fold_tensors(
    store: FeatureStore,
    tok_keys: list[str],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y_train: np.ndarray,
    use_orig: bool,
    y_orig: np.ndarray | None,
    min_freq: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Leak-free fold-internal token vocab remapping (0 = <UNK>) & numeric standardization."""
    n_tok = len(tok_keys)
    orig_offset = store.n_tr + store.n_te
    te_idx = np.arange(store.n_tr, orig_offset, dtype=np.int32)
    if use_orig and y_orig is not None:
        fit_idx = np.concatenate([tr_idx, np.arange(orig_offset, orig_offset + store.n_orig, dtype=np.int32)])
        y_fit = np.concatenate([y_train[tr_idx], y_orig]).astype(np.float32)
    else:
        fit_idx = tr_idx
        y_fit = y_train[tr_idx].astype(np.float32)

    tok_tr = np.empty((len(fit_idx), n_tok), dtype=np.int32)
    tok_va = np.empty((len(va_idx), n_tok), dtype=np.int32)
    tok_te = np.empty((store.n_te, n_tok), dtype=np.int32)
    vocab_sizes: list[int] = []

    for j, k in enumerate(tok_keys):
        tc = store.tok_1way[k]
        c_fit = np.concatenate([tc.tr[tr_idx], tc.orig]) if (use_orig and y_orig is not None) else tc.tr[tr_idx]
        c_va = tc.tr[va_idx]
        c_te = tc.te

        cnt = np.bincount(c_fit, minlength=tc.n_unique)
        keep = cnt >= min_freq
        remap = np.zeros(tc.n_unique, dtype=np.int32)  # 0 = <UNK>
        n_keep = int(keep.sum())
        remap[keep] = np.arange(1, n_keep + 1, dtype=np.int32)
        vocab_sizes.append(n_keep + 1)

        tok_tr[:, j] = remap[c_fit]
        tok_va[:, j] = remap[c_va]
        tok_te[:, j] = remap[c_te]

    # Numeric features (20 raw numerics, standardized on fit_idx, clipped [-6, 6])
    num_tr = np.column_stack([store.get_array(c)[fit_idx] for c in RAW_NUM_COLS]).astype(np.float32)
    num_va = np.column_stack([store.get_array(c)[va_idx] for c in RAW_NUM_COLS]).astype(np.float32)
    num_te = np.column_stack([store.get_array(c)[te_idx] for c in RAW_NUM_COLS]).astype(np.float32)

    # Log-scale monthly_income (col index 2) before standardizing
    mi_col = RAW_NUM_COLS.index("monthly_income")
    num_tr[:, mi_col] = np.log1p(np.maximum(num_tr[:, mi_col], 0.0))
    num_va[:, mi_col] = np.log1p(np.maximum(num_va[:, mi_col], 0.0))
    num_te[:, mi_col] = np.log1p(np.maximum(num_te[:, mi_col], 0.0))

    mu = num_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(num_tr.std(axis=0, keepdims=True), 1e-6)
    num_tr = np.clip((num_tr - mu) / sd, -6.0, 6.0).astype(np.float32)
    num_va = np.clip((num_va - mu) / sd, -6.0, 6.0).astype(np.float32)
    num_te = np.clip((num_te - mu) / sd, -6.0, 6.0).astype(np.float32)

    return tok_tr, tok_va, tok_te, num_tr, num_va, num_te, y_fit, vocab_sizes


@torch.no_grad()
def _predict_batched(
    model: nn.Module,
    tok_t: torch.Tensor,
    num_t: torch.Tensor,
    batch_size: int = 8192,
    use_amp: bool = True,
) -> np.ndarray:
    model.eval()
    n = tok_t.size(0)
    preds = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(tok_t[start:end].long(), num_t[start:end]).mean(dim=-1)
        preds[start:end] = torch.sigmoid(logits.float()).cpu().numpy()
    return preds


def train_one_fold(
    store: FeatureStore,
    tok_keys: list[str],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    y_train: np.ndarray,
    use_orig: bool,
    y_orig: np.ndarray | None,
    seed: int = 42,
    max_epochs: int = 24,
    patience: int = 5,
    batch_size: int = 2048,
    lr: float = 2.0e-3,
    weight_decay: float = 3.0e-4,
    label_smoothing: float = 0.0,
    d_hidden: int = 256,
    dropout: float = 0.22,
    predict_test: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    tok_tr, tok_va, tok_te, num_tr, num_va, num_te, y_fit, vocab_sizes = _prepare_fold_tensors(
        store, tok_keys, tr_idx, va_idx, y_train, use_orig, y_orig, min_freq=5
    )
    y_va = y_train[va_idx].astype(np.int32)

    t_tok_tr = torch.from_numpy(tok_tr).to(device, non_blocking=True)
    t_num_tr = torch.from_numpy(num_tr).to(device, non_blocking=True)
    t_y_tr = torch.from_numpy(y_fit).to(device, non_blocking=True)
    t_tok_va = torch.from_numpy(tok_va).to(device, non_blocking=True)
    t_num_va = torch.from_numpy(num_va).to(device, non_blocking=True)
    del tok_tr, tok_va, num_tr, num_va

    model = TokDCNResNet(
        vocab_sizes=vocab_sizes,
        n_num=len(RAW_NUM_COLS),
        n_freqs=8,
        d_plr=8,
        d_hidden=d_hidden,
        n_cross=3,
        n_res=2,
        n_heads=4,
        dropout=dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_train = len(y_fit)
    steps_per_epoch = math.ceil(n_train / batch_size)
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_va_pred: np.ndarray | None = None
    wait = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_auc": [], "val_loss": []}

    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        running_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx_tok = t_tok_tr[idx].long()
            bx_num = t_num_tr[idx]
            by = t_y_tr[idx]
            if label_smoothing > 0.0:
                by = by * (1.0 - label_smoothing) + 0.5 * label_smoothing

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(bx_tok, bx_num)  # (B, k)
                loss = F.binary_cross_entropy_with_logits(logits, by.unsqueeze(-1).expand_as(logits))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.detach().item())
            n_batches += 1

        va_pred = _predict_batched(model, t_tok_va, t_num_va, batch_size=8192, use_amp=use_amp)
        va_auc = float(roc_auc_score(y_va, va_pred))
        va_ll = float(log_loss(y_va, np.clip(va_pred, 1e-6, 1.0 - 1e-6)))
        tr_ll = running_loss / max(1, n_batches)

        history["train_loss"].append(round(tr_ll, 6))
        history["val_auc"].append(round(va_auc, 6))
        history["val_loss"].append(round(va_ll, 6))

        if va_auc > best_auc + 1e-6:
            best_auc = va_auc
            best_epoch = epoch
            best_va_pred = va_pred
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    te_pred = None
    if predict_test and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        t_tok_te = torch.from_numpy(tok_te).to(device, non_blocking=True)
        t_num_te = torch.from_numpy(num_te).to(device, non_blocking=True)
        te_pred = _predict_batched(model, t_tok_te, t_num_te, batch_size=8192, use_amp=use_amp)
        del t_tok_te, t_num_te

    elapsed = time.time() - t0
    del t_tok_tr, t_num_tr, t_y_tr, t_tok_va, t_num_va, model, optimizer, best_state, tok_te, num_te
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    assert best_va_pred is not None
    info = {
        "best_auc": round(best_auc, 6),
        "best_epoch": best_epoch,
        "epochs_run": len(history["val_auc"]),
        "n_params": n_params,
        "elapsed_sec": round(elapsed, 1),
        "label_smoothing": label_smoothing,
        "history": history,
    }
    return best_va_pred, te_pred, info


def run_dl_5fold(
    store: FeatureStore,
    y_train: np.ndarray,
    y_orig: np.ndarray | None,
    folds: list[tuple[np.ndarray, np.ndarray]],
    use_orig: bool = True,
    seed: int = 42,
    ablate_ls_fold0: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run optional label-smoothing check on fold 0, then full 5-fold TokDCNResNet."""
    tok_keys = list(store.tok_1way.keys())  # 27 raw + mi_lead3 = 28 tokens
    chosen_ls = 0.0
    ls_ablation: dict[str, Any] = {}

    if ablate_ls_fold0:
        tr0, va0 = folds[0]
        _, _, info_0 = train_one_fold(
            store, tok_keys, tr0, va0, y_train, use_orig, y_orig,
            seed=seed + 1000, max_epochs=18, patience=4, label_smoothing=0.0, predict_test=False,
        )
        _, _, info_ls = train_one_fold(
            store, tok_keys, tr0, va0, y_train, use_orig, y_orig,
            seed=seed + 1000, max_epochs=18, patience=4, label_smoothing=0.005, predict_test=False,
        )
        ls_ablation = {
            "ls_0.0_auc": info_0["best_auc"],
            "ls_0.005_auc": info_ls["best_auc"],
            "delta": round(info_ls["best_auc"] - info_0["best_auc"], 6),
        }
        chosen_ls = 0.005 if info_ls["best_auc"] > info_0["best_auc"] + 2e-5 else 0.0
        print(
            f"  [DL fold0 LS ablation] ls=0.0 -> {info_0['best_auc']:.6f} | "
            f"ls=0.005 -> {info_ls['best_auc']:.6f} | chosen={chosen_ls}",
            flush=True,
        )

    t_all = time.time()
    oof = np.zeros(len(y_train), dtype=np.float64)
    pred = np.zeros(store.n_te, dtype=np.float64)
    fold_infos: list[dict[str, Any]] = []

    for fi, (tr_i, va_i) in enumerate(folds, 1):
        va_p, te_p, info = train_one_fold(
            store, tok_keys, tr_i, va_i, y_train, use_orig, y_orig,
            seed=seed + fi, max_epochs=25, patience=5, label_smoothing=chosen_ls, predict_test=True,
        )
        assert te_p is not None
        oof[va_i] = va_p
        pred += te_p / len(folds)
        fold_infos.append(info)
        print(
            f"  [dl_tok_dcn_res] fold={fi} auc={info['best_auc']:.6f} "
            f"best_ep={info['best_epoch']}/{info['epochs_run']} ({info['elapsed_sec']:.1f}s)",
            flush=True,
        )

    oof_auc = float(roc_auc_score(y_train, oof))
    oof_ll = float(log_loss(y_train, np.clip(oof, 1e-6, 1.0 - 1e-6)))
    print(f"==> [dl_tok_dcn_res] OOF AUC = {oof_auc:.6f} | LL = {oof_ll:.6f} ({time.time()-t_all:.1f}s)", flush=True)

    meta = {
        "oof_auc": round(oof_auc, 6),
        "oof_logloss": round(oof_ll, 6),
        "n_params": fold_infos[0]["n_params"],
        "n_tokens": len(tok_keys),
        "chosen_label_smoothing": chosen_ls,
        "ls_ablation_fold0": ls_ablation,
        "elapsed_sec": round(time.time() - t_all, 1),
        "fold_aucs": [fi["best_auc"] for fi in fold_infos],
        "fold_best_epochs": [fi["best_epoch"] for fi in fold_infos],
        "fold0_history": fold_infos[0]["history"],
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    return oof, pred, meta
