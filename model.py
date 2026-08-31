"""
model.py

Defines the LSTM network that learns to predict "the next note"
given a sequence of previous notes.

WHY LSTM: music, like text, is sequential - what comes next depends on
what came before. LSTM layers are designed to remember patterns over
a sequence, which is exactly what we need to learn melodic/harmonic structure.

ARCHITECTURE:
    Embedding      -> turns integer note IDs into dense vectors
    LSTM (x2)      -> learns sequential patterns, stacked for more capacity
    Dropout        -> reduces overfitting (music datasets are usually small)
    Dense(softmax) -> outputs a probability distribution over the vocabulary
                       (i.e. "how likely is each possible next note")
"""

from tensorflow import keras
from tensorflow.keras import layers


def build_model(vocab_size, sequence_length, embedding_dim=100, lstm_units=256):
    model = keras.Sequential([
        layers.Input(shape=(sequence_length,)),
        layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim),
        layers.LSTM(lstm_units, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(lstm_units),
        layers.Dropout(0.3),
        layers.Dense(vocab_size, activation="softmax"),
    ])

    model.compile(
        loss="sparse_categorical_crossentropy",  # y is an integer class, not one-hot
        optimizer="adam",
        metrics=["accuracy"],
    )

    return model
