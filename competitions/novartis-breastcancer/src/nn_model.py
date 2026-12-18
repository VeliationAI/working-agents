import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SurvivalMLP(nn.Module):
    """Compact residual MLP with LayerNorm + SiLU + Dropout for small-n survival ranking."""

    def __init__(self, in_dim, hidden=64, dropout=0.45):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, 1)
        # Skip linear connection (so it starts near CoxRidge and learns nonlinear residuals!)
        self.skip = nn.Linear(in_dim, 1, bias=False)

    def forward(self, x):
        h = self.inp(x)
        h = h + 0.5 * self.block(h)
        return (self.head(h) + 0.5 * self.skip(x)).squeeze(-1)


def cox_ph_loss(risk, times, events):
    """Exact Breslow negative partial log-likelihood (full-batch PyTorch)."""
    order = torch.argsort(times, descending=True)
    r = risk[order].clamp(-25.0, 25.0)
    e = events[order]
    n_ev = e.sum().clamp(min=1.0)
    # log-cumsum-exp stably
    log_cum = torch.logcumsumexp(r, dim=0)
    return -torch.sum(e * (r - log_cum)) / n_ev


def pairwise_rank_loss(risk, comp_mask, ev_idx, n_pairs):
    diff = risk[ev_idx].unsqueeze(1) - risk.unsqueeze(0)
    return (F.softplus(-diff) * comp_mask).sum() / n_pairs


def fit_predict_surv_mlp(
    X_tr, T_tr, E_tr, X_va, X_te=None,
    hidden=64, dropout=0.45, lr=2e-3, wd=8e-2, epochs=110,
    w_cox=0.6, w_rank=0.4, n_seeds=3, seed=42
):
    """Full-batch multi-seed DeepSurv + RankNet MLP with SWA over final 20% epochs."""
    torch.set_num_threads(1)
    Xt = torch.tensor(X_tr, dtype=torch.float32)
    Xv = torch.tensor(X_va, dtype=torch.float32)
    Xte = torch.tensor(X_te, dtype=torch.float32) if X_te is not None else None
    Tt = torch.tensor(T_tr, dtype=torch.float32)
    Et = torch.tensor(E_tr, dtype=torch.float32)

    ev_idx = torch.where(Et > 0.5)[0]
    comp_mask = ((Tt[ev_idx].unsqueeze(1) < Tt.unsqueeze(0)) | ((Tt[ev_idx].unsqueeze(1) == Tt.unsqueeze(0)) & (Et.unsqueeze(0) < 0.5))).float()
    n_pairs = comp_mask.sum().clamp(min=1.0)

    va_preds = np.zeros(len(X_va), dtype=np.float64)
    te_preds = np.zeros(len(X_te), dtype=np.float64) if X_te is not None else None
    swa_start = int(epochs * 0.75)

    for s in range(n_seeds):
        torch.manual_seed(seed + s * 131)
        np.random.seed(seed + s * 131)
        model = SurvivalMLP(X_tr.shape[1], hidden=hidden, dropout=dropout)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

        swa_v = np.zeros(len(X_va), dtype=np.float64)
        swa_t = np.zeros(len(X_te), dtype=np.float64) if X_te is not None else None
        cnt = 0

        for ep in range(epochs):
            model.train()
            opt.zero_grad()
            # Mild Gaussian input noise for domain-shift robustness
            x_in = Xt + 0.08 * torch.randn_like(Xt)
            r = model(x_in)
            loss = 0.0
            if w_cox > 0:
                loss = loss + w_cox * cox_ph_loss(r, Tt, Et)
            if w_rank > 0:
                loss = loss + w_rank * pairwise_rank_loss(r, comp_mask, ev_idx, n_pairs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            if ep >= swa_start and (ep % 3 == 0 or ep == epochs - 1):
                model.eval()
                with torch.no_grad():
                    pv = model(Xv).numpy()
                    swa_v += pv
                    if Xte is not None:
                        swa_t += model(Xte).numpy()
                    cnt += 1

        va_preds += swa_v / max(cnt, 1)
        if te_preds is not None:
            te_preds += swa_t / max(cnt, 1)

    va_preds /= n_seeds
    if te_preds is not None:
        te_preds /= n_seeds
    return va_preds, te_preds
