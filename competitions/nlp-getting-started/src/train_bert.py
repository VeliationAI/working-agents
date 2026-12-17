"""Fine-tune DistilBERT (or DeBERTa-v3-small) for disaster tweet F1."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .clean import build_text_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
N_SPLITS = 5
SEED = 42


class TweetDS(Dataset):
    def __init__(self, texts: list[str], labels: list[int] | None, tokenizer, max_len: int):
        self.texts = texts
        self.labels = labels
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int):
        enc = self.tok(
            self.texts[i],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[i], dtype=torch.long)
        return item


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _predict(model, loader, device) -> np.ndarray:
    model.eval()
    probs = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**batch).logits
        p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        probs.append(p)
    return np.concatenate(probs)


def _best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.25, 0.75, 51):
        f = f1_score(labels, (scores >= t).astype(int))
        if f > best_f:
            best_f, best_t = float(f), float(t)
    return best_t, best_f


def train_fold(
    model_name: str,
    texts_tr: list[str],
    y_tr: list[int],
    texts_va: list[str],
    y_va: list[int],
    texts_te: list[str],
    *,
    max_len: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    _set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)

    tr_ds = TweetDS(texts_tr, y_tr, tok, max_len)
    va_ds = TweetDS(texts_va, y_va, tok, max_len)
    te_ds = TweetDS(texts_te, None, tok, max_len)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(tr_loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best_state = None
    best_f1 = -1.0
    best_va = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tr_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += float(out.loss.item())
        va_prob = _predict(model, va_loader, device)
        f1 = f1_score(y_va, (va_prob >= 0.5).astype(int))
        print(
            f"  epoch={epoch} loss={total_loss/max(len(tr_loader),1):.4f} va_f1@0.5={f1:.5f}",
            flush=True,
        )
        if f1 > best_f1:
            best_f1 = f1
            best_va = va_prob
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None and best_va is not None
    model.load_state_dict(best_state)
    model.to(device)
    te_prob = _predict(model, te_loader, device)
    # free GPU
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_va, te_prob, best_f1


def train(
    model_name: str = "distilbert-base-uncased",
    max_len: int = 96,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    n_splits: int = N_SPLITS,
) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} model={model_name}", flush=True)

    train_df = pd.read_csv(DATA / "train.csv")
    test_df = pd.read_csv(DATA / "test.csv")
    # Include keyword as text prefix (soft signal; not target-encoded)
    texts = build_text_features(train_df, use_keyword=True).tolist()
    texts_te = build_text_features(test_df, use_keyword=True).tolist()
    y = train_df["target"].to_numpy()
    ids = test_df["id"].copy()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y), dtype=np.float64)
    pred = np.zeros(len(test_df), dtype=np.float64)
    fold_f1s: list[float] = []
    t0 = time.time()

    for fold, (tr, va) in enumerate(skf.split(texts, y), 1):
        print(f"=== fold {fold}/{n_splits} ===", flush=True)
        va_prob, te_prob, fold_f1 = train_fold(
            model_name,
            [texts[i] for i in tr],
            y[tr].tolist(),
            [texts[i] for i in va],
            y[va].tolist(),
            texts_te,
            max_len=max_len,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            seed=SEED + fold,
        )
        oof[va] = va_prob
        pred += te_prob / n_splits
        fold_f1s.append(float(fold_f1))
        print(f"fold={fold} best_va_f1@0.5={fold_f1:.5f}", flush=True)

    thr, oof_f1 = _best_threshold(oof, y)
    print(f"OOF F1={oof_f1:.5f} thr={thr:.4f}", flush=True)

    tag = model_name.split("/")[-1].replace("-", "_")
    sub_path = OUT / f"submission_{tag}.csv"
    pd.DataFrame({"id": ids, "target": (pred >= thr).astype(int)}).to_csv(sub_path, index=False)
    # update default submission if better than existing meta
    default = OUT / "submission.csv"
    pd.DataFrame({"id": ids, "target": (pred >= thr).astype(int)}).to_csv(default, index=False)

    meta = {
        "model": model_name,
        "device": str(device),
        "fold_f1_at_0_5": fold_f1s,
        "oof_f1": oof_f1,
        "threshold": thr,
        "max_len": max_len,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "elapsed_s": time.time() - t0,
        "submission": str(sub_path),
    }
    (MODELS / f"meta_{tag}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    np.save(MODELS / f"oof_{tag}.npy", oof)
    np.save(MODELS / f"pred_{tag}.npy", pred)
    print(json.dumps({"oof_f1": oof_f1, "submission": str(sub_path)}, indent=2), flush=True)
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--max-len", type=int, default=96)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--folds", type=int, default=5)
    args = p.parse_args()
    train(
        model_name=args.model,
        max_len=args.max_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_splits=args.folds,
    )


if __name__ == "__main__":
    main()
