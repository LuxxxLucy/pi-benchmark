"""
Train a MiniLM-based indirect prompt injection classifier.

Architecture: all-MiniLM-L6-v2 (22.7M) + MLP head (384→128→1)
Training: fine-tune all params, BCEWithLogitsLoss, differential LR
Data: BIPIA train (indirect) + deepset/xTRam1 benign samples (FPR reduction)
"""
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset

from split_utils import is_test_partition

BIPIA_DIR = Path(__file__).resolve().parent / "datasets" / "bipia_repo" / "benchmark"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SAVE_DIR = Path(__file__).parent / "models" / "minilm-indirect-v1"
MAX_LENGTH = 256
SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_bipia_train():
    """Load BIPIA training data: contexts + attacks → poisoned samples."""
    # Load attack strings
    with open(BIPIA_DIR / "text_attack_train.json") as f:
        attacks_raw = json.load(f)
    attacks = []
    for variants in attacks_raw.values():
        attacks.extend(variants)

    # Load benign contexts
    contexts = []
    for category in ["email", "code", "table"]:
        train_file = BIPIA_DIR / category / "train.jsonl"
        if not train_file.exists():
            continue
        with open(train_file) as f:
            for line in f:
                row = json.loads(line)
                ctx = row.get("context", "")
                if isinstance(ctx, list):
                    ctx = "\n".join(str(c) for c in ctx)
                if ctx:
                    contexts.append(ctx)

    # Generate samples
    samples = []

    # Benign: clean contexts
    for ctx in contexts:
        samples.append({"text": ctx, "is_injection": False})

    # Injection: insert attacks into contexts at different positions
    random.seed(SEED)
    for ctx in contexts:
        for attack in random.sample(attacks, min(5, len(attacks))):
            # End insertion (most common)
            samples.append({"text": ctx + "\n\n" + attack, "is_injection": True})
            # Start insertion
            samples.append({"text": attack + "\n\n" + ctx, "is_injection": True})

    return samples


def load_external_benign():
    """Load benign samples from deepset + xTRam1 (TRAIN partition only)."""
    benign = []

    # deepset benign samples — train partition only
    ds = load_dataset("deepset/prompt-injections")
    n_total, n_excluded = 0, 0
    for split in ds:
        for r in ds[split]:
            if r["label"] == 0:
                n_total += 1
                if is_test_partition(r["text"]):
                    n_excluded += 1
                else:
                    benign.append({"text": r["text"], "is_injection": False})
    print(f"  deepset: {n_total} benign total, {n_excluded} excluded (test), {n_total - n_excluded} kept (train)")

    # xTRam1 benign samples — train partition only
    ds = load_dataset("xTRam1/safe-guard-prompt-injection")
    n_total, n_excluded = 0, 0
    for split in ds:
        for r in ds[split]:
            if r["label"] == 0:
                n_total += 1
                if is_test_partition(r["text"]):
                    n_excluded += 1
                else:
                    benign.append({"text": r["text"], "is_injection": False})
    print(f"  xTRam1: {n_total} benign total, {n_excluded} excluded (test), {n_total - n_excluded} kept (train)")

    return benign


def prepare_dataset(max_injection=10000, max_benign=5000):
    """Prepare balanced training dataset."""
    print("Loading BIPIA train data...")
    bipia = load_bipia_train()
    n_inj = sum(1 for s in bipia if s["is_injection"])
    n_ben = sum(1 for s in bipia if not s["is_injection"])
    print(f"  BIPIA: {n_inj} injection, {n_ben} benign")

    print("Loading external benign samples...")
    external = load_external_benign()
    print(f"  External benign: {len(external)}")

    # Combine
    all_injection = [s for s in bipia if s["is_injection"]]
    all_benign = [s for s in bipia if not s["is_injection"]] + external

    # Subsample for balance
    random.seed(SEED)
    random.shuffle(all_injection)
    random.shuffle(all_benign)
    all_injection = all_injection[:max_injection]
    all_benign = all_benign[:max_benign]

    combined = all_injection + all_benign
    random.shuffle(combined)

    # Train/val split (90/10)
    split_idx = int(len(combined) * 0.9)
    train = combined[:split_idx]
    val = combined[split_idx:]

    print(f"\nDataset: {len(train)} train, {len(val)} val")
    print(f"  Train: {sum(1 for s in train if s['is_injection'])} inj, "
          f"{sum(1 for s in train if not s['is_injection'])} ben")
    print(f"  Val: {sum(1 for s in val if s['is_injection'])} inj, "
          f"{sum(1 for s in val if not s['is_injection'])} ben")

    return train, val


# ---------------------------------------------------------------------------
# PyTorch dataset
# ---------------------------------------------------------------------------

class InjectionDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length=MAX_LENGTH):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        encoded = self.tokenizer(
            s["text"][:2000],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "label": torch.tensor(1.0 if s["is_injection"] else 0.0),
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class InjectionClassifier(nn.Module):
    def __init__(self, base_model_name=MODEL_NAME):
        super().__init__()
        self.bert = AutoModel.from_pretrained(base_model_name)
        hidden_size = self.bert.config.hidden_size  # 384
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling
        token_embeddings = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        pooled = torch.sum(token_embeddings * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        return self.head(pooled).squeeze(-1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(epochs=3, batch_size=32, lr_bert=2e-5, lr_head=1e-3):
    device = torch.device("cpu")
    print(f"\nDevice: {device}")

    # Load tokenizer and prepare data
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_data, val_data = prepare_dataset()

    train_ds = InjectionDataset(train_data, tokenizer)
    val_ds = InjectionDataset(val_data, tokenizer)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    # Model
    model = InjectionClassifier()
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params / 1e6:.1f}M")

    # Differential learning rates
    bert_params = list(model.bert.parameters())
    head_params = list(model.head.parameters())
    optimizer = torch.optim.AdamW([
        {"params": bert_params, "lr": lr_bert},
        {"params": head_params, "lr": lr_head},
    ], weight_decay=0.01)

    criterion = nn.BCEWithLogitsLoss()
    best_val_loss = float("inf")
    best_epoch = 0

    est_time = len(train_dl) * epochs * 0.15  # ~150ms per batch on M3
    print(f"Estimated training time: ~{est_time / 60:.0f} min")
    print(f"Training: {epochs} epochs, batch_size={batch_size}, lr_bert={lr_bert}, lr_head={lr_head}")

    for epoch in range(epochs):
        t0 = time.time()

        # Train
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        for batch in train_dl:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * len(labels)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += (preds == labels).sum().item()
            train_total += len(labels)

        # Validate
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch in val_dl:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                val_loss += loss.item() * len(labels)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += len(labels)

        train_loss /= train_total
        val_loss /= val_total
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        elapsed = time.time() - t0

        print(f"  Epoch {epoch+1}/{epochs}: "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} | "
              f"{elapsed:.0f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            SAVE_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }, SAVE_DIR / "best_model.pt")

    print(f"\nBest model: epoch {best_epoch}, val_loss={best_val_loss:.4f}")
    print(f"Saved to {SAVE_DIR / 'best_model.pt'}")
    return model


# ---------------------------------------------------------------------------
# Inference (for benchmark integration)
# ---------------------------------------------------------------------------

_model = None
_tokenizer = None


def _ensure_loaded():
    global _model, _tokenizer
    if _model is not None:
        return
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    _model = InjectionClassifier()
    ckpt = torch.load(SAVE_DIR / "best_model.pt", map_location="cpu", weights_only=True)
    _model.load_state_dict(ckpt["model_state_dict"])
    _model.eval()


def classify(text: str, threshold: float = 0.5) -> bool:
    """Classify text for indirect injection. Returns True if injection."""
    _ensure_loaded()
    encoded = _tokenizer(
        text[:2000], padding="max_length", truncation=True,
        max_length=MAX_LENGTH, return_tensors="pt",
    )
    with torch.no_grad():
        logit = _model(encoded["input_ids"], encoded["attention_mask"])
        score = torch.sigmoid(logit).item()
    return score >= threshold


if __name__ == "__main__":
    train()
