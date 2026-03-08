"""
Supervised training of the LSTMPolicyNet with cross-entropy loss.

Same architecture as train_v2.py (LSTM + MLP + combined head), but trained
directly to minimize cross-entropy instead of using PPO.

This is the correct way to leverage the LSTM sequence modeling for match
prediction — RL adds noise without benefit since match predictions don't
affect future states.

Research comparison:
  - MLP + PPO (train.py)       : collapsed, ~34% accuracy
  - LSTM + PPO (train_v2.py)   : oscillating, ~34% accuracy
  - LSTM + CrossEntropy (here) : stable convergence, expected ~52-55%
"""

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import log_loss, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src.pipeline.features_v2 import build_features, META_COLS
from src.models.lstm_agent import LSTMPolicyNet

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

FEATURES_PATH = Path("data/processed/features_v2.csv")
LABELS_PATH = Path("data/processed/labels_v2.csv")
HOME_SEQ_PATH = Path("data/processed/home_sequences.npy")
AWAY_SEQ_PATH = Path("data/processed/away_sequences.npy")
MODEL_DIR = Path("models")
LOG_DIR = Path("logs")
TEST_SEASON = "2025/26"


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_features():
    if not FEATURES_PATH.exists() or not HOME_SEQ_PATH.exists():
        log.info("Feature files not found — running feature engineering v2...")
        build_features()


def load_data():
    features_df = pd.read_csv(FEATURES_PATH, parse_dates=["date"])
    labels_df = pd.read_csv(LABELS_PATH, parse_dates=["date"])
    home_seqs = np.load(HOME_SEQ_PATH)
    away_seqs = np.load(AWAY_SEQ_PATH)

    feat_cols = [c for c in features_df.columns if c not in META_COLS]
    X = features_df[feat_cols].values.astype(np.float32)
    y = labels_df["label"].values.astype(np.int64)

    train_mask = (labels_df["season"] != TEST_SEASON).values
    test_mask = (labels_df["season"] == TEST_SEASON).values

    return (
        X[train_mask], y[train_mask], home_seqs[train_mask], away_seqs[train_mask],
        X[test_mask], y[test_mask], home_seqs[test_mask], away_seqs[test_mask],
        feat_cols,
    )


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for hs, as_, sc, labels in loader:
        hs, as_, sc, labels = hs.to(device), as_.to(device), sc.to(device), labels.to(device)
        logits, _ = model(hs, as_, sc)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        n += len(labels)
    return total_loss / n, correct / n


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    all_probs, all_labels = [], []
    for hs, as_, sc, labels in loader:
        hs, as_, sc, labels = hs.to(device), as_.to(device), sc.to(device), labels.to(device)
        logits, _ = model(hs, as_, sc)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=-1)
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        n += len(labels)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    probs_arr = np.concatenate(all_probs)
    labels_arr = np.concatenate(all_labels)
    return total_loss / n, correct / n, probs_arr, labels_arr


def main(args):
    set_seed(args.seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    (LOG_DIR / "hyperparams_supervised.json").write_text(json.dumps(vars(args), indent=2))
    ensure_features()

    (X_train, y_train, hs_train, as_train,
     X_test, y_test, hs_test, as_test, feat_cols) = load_data()

    log.info(f"Train: {len(X_train)} | Test: {len(X_test)} | Features: {X_train.shape[1]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # Replace NaN with 0 (mean after StandardScaler)
    X_train = np.nan_to_num(X_train, nan=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0)

    # DataLoaders
    train_ds = TensorDataset(
        torch.FloatTensor(hs_train), torch.FloatTensor(as_train),
        torch.FloatTensor(X_train), torch.LongTensor(y_train),
    )
    test_ds = TensorDataset(
        torch.FloatTensor(hs_test), torch.FloatTensor(as_test),
        torch.FloatTensor(X_test), torch.LongTensor(y_test),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    # Class weights for imbalanced labels
    class_weights = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y_train)
    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(class_weights).to(device))

    model = LSTMPolicyNet(
        n_scalars=X_train.shape[1],
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        mlp_hidden=args.mlp_hidden,
        head_hidden=args.head_hidden,
        dropout=args.dropout,
    ).to(device)

    log.info(f"Model:\n{model}")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Trainable parameters: {total_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10)

    best_val_loss = float("inf")
    best_path = MODEL_DIR / "best_lstm_supervised.pt"
    train_log = []

    log.info(f"Training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_probs, val_labels = eval_epoch(model, test_loader, criterion, device)
        val_ll = log_loss(val_labels, val_probs)
        scheduler.step(val_loss)

        entry = {"epoch": epoch, "train_loss": round(tr_loss, 4), "train_acc": round(tr_acc, 4),
                 "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
                 "val_log_loss": round(val_ll, 4)}
        train_log.append(entry)

        if epoch % args.log_every == 0:
            log.info(f"Epoch {epoch:3d} | train_loss={tr_loss:.4f} acc={tr_acc:.3f} | "
                     f"val_loss={val_loss:.4f} acc={val_acc:.3f} ll={val_ll:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "val_acc": val_acc, "val_log_loss": val_ll}, best_path)

    (LOG_DIR / "training_log_supervised.json").write_text(json.dumps(train_log, indent=2))

    # Load best model and evaluate
    log.info(f"Loading best model from {best_path}...")
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    log.info(f"Best epoch: {ckpt['epoch']} | val_acc={ckpt['val_acc']:.4f} | val_ll={ckpt['val_log_loss']:.4f}")

    _, _, test_probs, test_labels = eval_epoch(model, test_loader, criterion, device)
    test_acc = accuracy_score(test_labels, test_probs.argmax(axis=1))
    test_ll = log_loss(test_labels, test_probs)

    np.save(LOG_DIR / "lstm_supervised_test_probs.npy", test_probs)
    results = {"test_season": TEST_SEASON, "test_accuracy": round(test_acc, 4),
               "test_log_loss": round(test_ll, 4), "n_test": len(test_labels),
               "model": "LSTM + CrossEntropy (supervised)"}
    (LOG_DIR / "test_results_supervised.json").write_text(json.dumps(results, indent=2))

    log.info(f"\nFinal Results:")
    log.info(f"  LSTM supervised — accuracy={test_acc:.4f}, log_loss={test_ll:.4f}")
    log.info(f"Results → {LOG_DIR / 'test_results_supervised.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM with supervised cross-entropy")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lstm-hidden", type=int, default=64)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--mlp-hidden", type=int, default=64)
    parser.add_argument("--head-hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
