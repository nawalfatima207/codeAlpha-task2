"""
preprocess.py

Turns a folder of MIDI files into training-ready sequences.

WHAT THIS DOES, STEP BY STEP:
1. Walks through every .mid file in MIDI_DIR.
2. Uses music21 to parse each file into a stream of Note/Chord objects.
3. Converts each Note/Chord into a single string "token":
     - a Note becomes its pitch name, e.g. "C4"
     - a Chord becomes its pitch classes joined by dots, e.g. "4.8.11"
   This is exactly like turning a sentence into words before training
   a text model - each token is one "unit" of music.
4. Builds a vocabulary: a mapping from each unique token to an integer ID.
5. Slices the full token sequence into overlapping windows of length
   SEQUENCE_LENGTH -> the model will learn to predict the next token
   given the previous SEQUENCE_LENGTH tokens.
6. Saves everything (X, y, vocab) to disk so train.py can load it directly.

USAGE:
    python preprocess.py
"""

import glob
import pickle
import numpy as np
from music21 import converter, note, chord

MIDI_DIR = "data/midi"          # point this at your folder of .mid files
SEQUENCE_LENGTH = 100            # how many notes the model sees before predicting the next one
OUTPUT_DIR = "output"


def extract_tokens_from_file(midi_path):
    """Parse one MIDI file and return a list of string tokens (notes/chords in order)."""
    tokens = []
    try:
        score = converter.parse(midi_path)
    except Exception as e:
        print(f"  skipping {midi_path}: could not parse ({e})")
        return tokens

    # flatten combines all instrument parts into one linear stream of events
    parts = score.flatten().notes

    for element in parts:
        if isinstance(element, note.Note):
            tokens.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            # represent a chord as its pitch classes, dot-separated
            tokens.append('.'.join(str(n) for n in element.normalOrder))

    return tokens


def build_dataset():
    midi_files = glob.glob(f"{MIDI_DIR}/*.mid") + glob.glob(f"{MIDI_DIR}/*.midi")
    if not midi_files:
        raise FileNotFoundError(
            f"No .mid files found in {MIDI_DIR}. Add some MIDI files there first."
        )

    print(f"Found {len(midi_files)} MIDI files. Parsing...")

    all_tokens = []
    for i, path in enumerate(midi_files, 1):
        tokens = extract_tokens_from_file(path)
        all_tokens.extend(tokens)
        print(f"  [{i}/{len(midi_files)}] {path}: {len(tokens)} tokens")

    if len(all_tokens) < SEQUENCE_LENGTH + 1:
        raise ValueError(
            "Not enough notes collected to form even one training sequence. "
            "Add more/longer MIDI files."
        )

    # build vocabulary: unique tokens -> integer IDs (sorted for reproducibility)
    vocab = sorted(set(all_tokens))
    token_to_int = {token: i for i, token in enumerate(vocab)}

    print(f"\nTotal tokens: {len(all_tokens)}")
    print(f"Vocabulary size (unique notes/chords): {len(vocab)}")

    # build input/output sequence pairs via a sliding window
    network_input = []
    network_output = []
    for i in range(len(all_tokens) - SEQUENCE_LENGTH):
        seq_in = all_tokens[i:i + SEQUENCE_LENGTH]
        seq_out = all_tokens[i + SEQUENCE_LENGTH]
        network_input.append([token_to_int[t] for t in seq_in])
        network_output.append(token_to_int[seq_out])

    X = np.array(network_input)
    y = np.array(network_output)

    print(f"Built {len(X)} training sequences of length {SEQUENCE_LENGTH}")

    # save everything train.py needs
    np.save(f"{OUTPUT_DIR}/X.npy", X)
    np.save(f"{OUTPUT_DIR}/y.npy", y)
    with open(f"{OUTPUT_DIR}/vocab.pkl", "wb") as f:
        pickle.dump({"vocab": vocab, "token_to_int": token_to_int}, f)

    print(f"\nSaved X.npy, y.npy, vocab.pkl to {OUTPUT_DIR}/")


if __name__ == "__main__":
    build_dataset()
