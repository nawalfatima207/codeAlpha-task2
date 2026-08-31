# AI Music Generator

Generates new music by training an LSTM on MIDI note sequences.

## Project structure
```
music_generator/
├── data/midi/          <- put your .mid files here
├── output/              <- preprocessed data, trained model, generated MIDI all land here
├── preprocess.py         <- Step 1+2: parse MIDI -> note/chord tokens -> training sequences
├── model.py              <- Step 3: LSTM architecture definition
├── train.py               <- Step 4: trains the model on your sequences
├── generate.py            <- Step 5+6: generates new note sequences, saves as .mid
└── requirements.txt
```

## How to run

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Add MIDI files to `data/midi/` (see the MAESTRO dataset for a good starting set:
   https://magenta.tensorflow.org/datasets/maestro — download the "MIDI only" version).

3. Preprocess:
```bash
python preprocess.py
```
This reads every MIDI file, turns it into note/chord tokens, and saves
`X.npy`, `y.npy`, and `vocab.pkl` into `output/`.

4. Train:
```bash
python train.py
```
Trains the LSTM. Checkpoints save automatically to `output/model_best.keras`,
and the final model saves to `output/model_final.keras`. This is the slow
step — expect anywhere from minutes to hours depending on dataset size and
whether you have a GPU.

5. Generate:
```bash
python generate.py
```
Produces `output/generated.mid` — open it in any MIDI player, DAW
(GarageBand, FL Studio, MuseScore), or convert it to audio with a
soundfont/synthesizer of your choice.

## Notes on tuning
- `SEQUENCE_LENGTH` (in preprocess.py/train.py/generate.py, must match across all three) —
  how many notes of context the model uses. Longer = more context but slower training.
- `TEMPERATURE` (in generate.py) — higher values produce more surprising/creative output,
  lower values produce safer, more repetitive output. Try values between 0.5 and 1.5.
- If training accuracy plateaus low, your dataset is likely too small or too varied —
  try narrowing to a single instrument/composer/style.
