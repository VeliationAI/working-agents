"""Fine-tune Hugging Face DistilBERT on rows serialized as text.

Canonical 5-fold CV. Saves OOF predictions. Does not submit to the competition.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 192
EPOCHS = 1
BATCH = 64
TRAIN_CAP = 160_000


def find_csv(name: str) -> Path:
    matches = list(INPUT.rglob(name))
    comp = [p for p in matches if "playground-series-s6e12" in str(p)]
    if comp:
        return comp[0]
    if matches:
        return matches[0]
    raise FileNotFoundError(name)


def serialize(df: pd.DataFrame, features: list[str]) -> list[str]:
    parts = []
    for col in features:
        parts.append(col.replace("_", " ") + ": " + df[col].astype(str))
    text = parts[0]
    for part in parts[1:]:
        text = text + "; " + part
    return text.tolist()


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=MAX_LEN,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


@torch.no_grad()
def predict(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**batch).logits
        out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = pd.read_csv(find_csv("train.csv"))
    test = pd.read_csv(find_csv("test.csv"))
    y = (train["attrition"].astype(str) == "Yes").to_numpy(int)
    features = [c for c in train.columns if c not in {"id", "attrition"}]
    train_text = serialize(train, features)
    test_text = serialize(test, features)
    print("example:", train_text[0], flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(train, y))
    oof = np.zeros(len(train), dtype=np.float64)
    test_pred = np.zeros(len(test), dtype=np.float64)
    fold_scores = []

    test_loader = DataLoader(TextDataset(test_text, None, tokenizer), batch_size=BATCH * 2, shuffle=False, num_workers=2)

    for fold, (tr, va) in enumerate(folds):
        if len(tr) > TRAIN_CAP:
            fit_idx, _ = train_test_split(tr, train_size=TRAIN_CAP, stratify=y[tr], random_state=42 + fold)
        else:
            fit_idx = tr
        torch.manual_seed(42 + fold)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
        fit_loader = DataLoader(
            TextDataset([train_text[i] for i in fit_idx], y[fit_idx], tokenizer),
            batch_size=BATCH,
            shuffle=True,
            num_workers=2,
        )
        val_loader = DataLoader(
            TextDataset([train_text[i] for i in va], None, tokenizer),
            batch_size=BATCH * 2,
            shuffle=False,
            num_workers=2,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        steps = EPOCHS * len(fit_loader)
        sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        model.train()
        for epoch in range(EPOCHS):
            running = 0.0
            for step, batch in enumerate(fit_loader):
                batch = {k: v.to(device) for k, v in batch.items()}
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    loss = model(**batch).loss
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                running += float(loss.detach())
                if step % 200 == 0:
                    print(
                        f"fold {fold} epoch {epoch} step {step}/{len(fit_loader)} "
                        f"loss {running / (step + 1):.4f} elapsed={time.time()-t0:.0f}s",
                        flush=True,
                    )
        oof[va] = predict(model, val_loader, device)
        test_pred += predict(model, test_loader, device) / len(folds)
        auc = float(roc_auc_score(y[va], oof[va]))
        fold_scores.append(auc)
        np.save(OUT / "oof_distilbert.npy", oof)
        print(f"fold {fold}: AUC {auc:.6f} train_rows={len(fit_idx)} elapsed={time.time()-t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()

    np.save(OUT / "oof_distilbert.npy", oof)
    np.save(OUT / "test_distilbert.npy", test_pred)
    pd.DataFrame({"id": train["id"], "attrition": oof}).to_csv(OUT / "oof_distilbert.csv", index=False)
    pd.DataFrame({"id": test["id"], "attrition": test_pred}).to_csv(OUT / "submission_distilbert.csv", index=False)
    summary = {
        "model": MODEL_NAME,
        "oof_auc": float(roc_auc_score(y, oof)),
        "fold_auc": fold_scores,
        "epochs": EPOCHS,
        "train_cap_per_fold": TRAIN_CAP,
        "split": "StratifiedKFold(5, shuffle=True, random_state=42)",
        "seconds": time.time() - t0,
        "submitted": False,
    }
    (OUT / "distilbert_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
