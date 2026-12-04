import sys
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from transformers import get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (
    load_splits,
    ASVspoofDataset,
    read_waveform,
    fixed_length
)
from src.models import build_model
from src.train import predict_scores, DEVICE
from src.metrics import compute_eer


# Configuration

SEED = 42
MAX_EPOCHS = 5
PATIENCE = 2
BATCH_SIZE = 8
LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0
NUM_WORKERS = 4
DURATION_S = 4.0

SAVE = ROOT / "checkpoints/wav2vec2_full_asvspoof"
VAL_CSV = ROOT / "data/phonemedf/checkpoint_selection.csv"

SAVE.mkdir(parents=True, exist_ok=True)


# External validation dataset

class PhonemeDFDataset(Dataset):

    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        waveform = read_waveform({
            "bytes": None,
            "path": row["audio_path"]
        })

        waveform, mask = fixed_length(waveform, DURATION_S)

        return {
            "waveform": waveform,
            "attention_mask": mask,
            "label": torch.tensor(
                row["label"], dtype=torch.long
            )
        }


# Training loop

def train_one_epoch(
    model, loader, criterion, optimizer, scheduler
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    progress = tqdm(loader, desc="Train")

    for batch in progress:

        inputs = {
            key: batch[key].to(DEVICE)
            for key in model.input_keys
        }

        labels = batch["label"].to(DEVICE).float()

        optimizer.zero_grad(set_to_none=True)

        logits = model(**inputs)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=MAX_GRAD_NORM,
            error_if_nonfinite=True
        )

        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}"
        )

    return total_loss / total_samples


# Safe checkpoint saving

def save_checkpoint(data, path):

    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    assert torch.cuda.is_available(), "CUDA unavailable"
    assert VAL_CSV.exists(), f"Missing file: {VAL_CSV}"

    # Training: full ASVspoof 2019

    splits = load_splits()

    train_dataset = ConcatDataset([
        ASVspoofDataset(
            splits[split], duration_s=DURATION_S
        )
        for split in ["train", "validation", "test"]
    ])

    # Validation: PhonemeDF

    val_dataset = PhonemeDFDataset(VAL_CSV)

    assert len(train_dataset) == 121461
    assert len(val_dataset) == 2000

    print("Device:", DEVICE)
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    # Original pretrained wav2vec2

    model = build_model("wav2vec2").to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Learning rate scheduler

    total_steps = len(train_loader) * MAX_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    print("Total steps:", total_steps)
    print("Warmup steps:", warmup_steps)

    best_eer = float("inf")
    patience_counter = 0
    start_epoch = 0
    history = []

    last_path = SAVE / "last_checkpoint.pt"

    # Resume training

    if last_path.exists():

        ckpt = torch.load(
            last_path,
            map_location="cpu",
            weights_only=False
        )

        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])

        start_epoch = ckpt["epoch"] + 1
        best_eer = ckpt["best_eer"]
        patience_counter = ckpt["patience"]
        history = ckpt["history"]

        del ckpt

        print("Resuming from epoch", start_epoch + 1)

    # Training and validation

    for epoch in range(start_epoch, MAX_EPOCHS):

        if patience_counter >= PATIENCE:
            break

        print(f"\nEpoch {epoch + 1}/{MAX_EPOCHS}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler
        )

        # External validation

        labels, scores = predict_scores(
            model,
            val_loader,
            desc="PhonemeDF validation"
        )

        val_loss = criterion(
            scores.float(),
            labels.float()
        ).item()

        eer, threshold = compute_eer(
            labels.numpy(),
            scores.numpy()
        )

        score_std = scores.std().item()

        print(f"Train loss: {train_loss:.6f}")
        print(f"Validation loss: {val_loss:.6f}")
        print(f"Validation EER: {eer * 100:.2f}%")
        print(f"Score std: {score_std:.6f}")

        # Save every epoch

        save_checkpoint(
            model.state_dict(),
            SAVE / f"model_epoch_{epoch + 1}.pt"
        )

        # Save best model

        if eer < best_eer:

            best_eer = float(eer)
            patience_counter = 0

            save_checkpoint(
                model.state_dict(),
                SAVE / "model.pt"
            )

            print("Best model saved")

        else:
            patience_counter += 1

        # History

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_eer": float(eer),
            "best_eer": best_eer,
            "threshold": float(threshold),
            "score_std": score_std,
            "learning_rate": scheduler.get_last_lr()[0]
        })

        # Resume checkpoint

        save_checkpoint({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_eer": best_eer,
            "patience": patience_counter,
            "history": history
        }, last_path)

        pd.DataFrame(history).to_csv(
            SAVE / "history.csv",
            index=False
        )

        print("Checkpoint saved")

        if patience_counter >= PATIENCE:
            print("Early stopping")
            break

    print(f"\nBest validation EER: {best_eer * 100:.2f}%")
    print("Training completed")


if __name__ == "__main__":
    main()