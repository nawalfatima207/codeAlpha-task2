"""
train.py

Loads the preprocessed sequences (from preprocess.py) and trains the
LSTM model on them. Saves model checkpoints so you can stop/resume
and so generate.py can load the trained weights afterward.

USAGE:
    python train.py
"""

import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display needed, just save the plot to a file
import matplotlib.pyplot as plt
from tensorflow import keras
from model import build_model

OUTPUT_DIR = "output"
SEQUENCE_LENGTH = 100
EPOCHS = 40
BATCH_SIZE = 128

# Your first run used 40k sequences and took ~115s/epoch on CPU.
# 200k sequences at the same rate is roughly 10 min/epoch -> ~6-7 hours
# for 40 epochs. Run this overnight. Lower MAX_SEQUENCES if you need it
# to finish faster.
MAX_SEQUENCES = 200000


def train():
    print("Loading preprocessed data...")
    X = np.load(f"{OUTPUT_DIR}/X.npy")
    y = np.load(f"{OUTPUT_DIR}/y.npy")
    with open(f"{OUTPUT_DIR}/vocab.pkl", "rb") as f:
        vocab_data = pickle.load(f)
    vocab_size = len(vocab_data["vocab"])

    if len(X) > MAX_SEQUENCES:
        # take a random subset rather than just the first N, so we're not
        # only training on the beginning of the first few MIDI files
        rng = np.random.default_rng(seed=42)
        idx = rng.choice(len(X), size=MAX_SEQUENCES, replace=False)
        X, y = X[idx], y[idx]
        print(f"Dataset capped to {MAX_SEQUENCES} sequences (random subset) for CPU training")

    print(f"X shape: {X.shape}, y shape: {y.shape}, vocab size: {vocab_size}")

    model = build_model(vocab_size=vocab_size, sequence_length=SEQUENCE_LENGTH, lstm_units=128)
    model.summary()

    # save the best model as training progresses, and allow resuming
    checkpoint_cb = keras.callbacks.ModelCheckpoint(
        filepath=f"{OUTPUT_DIR}/model_best.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    # stop early if validation loss stops improving, to avoid wasting time
    # and to catch overfitting (which a pure "loss" metric would miss)
    early_stop_cb = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )

    print("\nStarting training...")
    history = model.fit(
        X, y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,  # holds out 10% to check the model isn't just memorizing
        callbacks=[checkpoint_cb, early_stop_cb],
    )

    model.save(f"{OUTPUT_DIR}/model_final.keras")
    print(f"\nTraining complete. Model saved to {OUTPUT_DIR}/model_final.keras")

    # save a loss curve plot - useful for your CodeAlpha writeup/README
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="train loss")
    plt.plot(history.history["val_loss"], label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/loss_curve.png")
    print(f"Saved loss curve to {OUTPUT_DIR}/loss_curve.png")


if __name__ == "__main__":
    train()