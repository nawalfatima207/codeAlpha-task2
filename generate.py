import pickle
import numpy as np
from tensorflow import keras
from music21 import stream, note, chord

OUTPUT_DIR = "output"
SEQUENCE_LENGTH = 100
NUM_NOTES_TO_GENERATE = 200
TEMPERATURE = 1.0   # >1.0 = more random/creative, <1.0 = more conservative/repetitive


def sample_with_temperature(predictions, temperature):
    """Sample an index from a probability distribution, adjusted by temperature."""
    predictions = np.asarray(predictions).astype("float64")
    predictions = np.log(predictions + 1e-9) / temperature
    exp_preds = np.exp(predictions)
    probs = exp_preds / np.sum(exp_preds)
    return np.random.choice(len(probs), p=probs)


def tokens_to_midi(tokens, output_path):
    """Convert a list of string tokens back into a MIDI file."""
    output_stream = stream.Stream()
    for token in tokens:
      
        if token.replace('.', '').isdigit():
            pitches = [int(p) for p in token.split('.')]
            output_stream.append(chord.Chord(pitches))
        else:
            # it's a single note, e.g. "C4"
            output_stream.append(note.Note(token))
    output_stream.write('midi', fp=output_path)


def generate():
    print("Loading model and vocabulary...")
    model = keras.models.load_model(f"{OUTPUT_DIR}/model_final.keras")
    with open(f"{OUTPUT_DIR}/vocab.pkl", "rb") as f:
        vocab_data = pickle.load(f)
    vocab = vocab_data["vocab"]
    token_to_int = vocab_data["token_to_int"]
    int_to_token = {i: t for t, i in token_to_int.items()}

    X = np.load(f"{OUTPUT_DIR}/X.npy")

    seed_idx = np.random.randint(0, len(X))
    pattern = list(X[seed_idx])

    print(f"Generating {NUM_NOTES_TO_GENERATE} notes...")
    generated_tokens = []
    for _ in range(NUM_NOTES_TO_GENERATE):
        input_seq = np.reshape(pattern, (1, SEQUENCE_LENGTH))
        prediction = model.predict(input_seq, verbose=0)[0]

        next_id = sample_with_temperature(prediction, TEMPERATURE)
        generated_tokens.append(int_to_token[next_id])

        pattern.append(next_id)
        pattern = pattern[1:]  # slide the window forward

    output_path = f"{OUTPUT_DIR}/generated.mid"
    tokens_to_midi(generated_tokens, output_path)
    print(f"Saved generated music to {output_path}")


if __name__ == "__main__":
    generate()