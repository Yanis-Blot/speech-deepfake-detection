# Deepfake detection

In this work, we are testing and comparing few ML approaches for deepfake recognition. Among them: MLP, CNN, RNN, LSTM, GRU, Transformers, hybrid pipelines, and pre-trained models.

Our goal is to make a comprehensive comparison, and to show, and more importantly, explain why an architecture performs better than another for this specific task.

## Repository Structure
```
speech-deepfake-detection/
├── src/                  # all shared code (imported, never copied)
│   ├── data.py           # dataset, preprocessing, dataloaders — SHARED
│   ├── features.py       # mel-spectrogram, MFCC, LFCC — SHARED
│   ├── metrics.py        # EER, accuracy — SHARED
│   ├── train.py          # single training loop for every model — SHARED
│   └── models/           # one file per architecture (one owner each)
│       └── __init__.py   # model registry: name → class
├── configs/              # one YAML file per experiment
├── notebooks/            # exploration only, one subfolder per person
├── results/              # one line per run → the final comparison table
└── requirements.txt      # pip install -r requirements.txt
```

**Important: Rules**
- Files marked SHARED change only through a reviewed pull request.
- Every model takes the same input: `(waveform [B, 64000], label)`.
- Every model is evaluated with `src/metrics.py`, on the same splits and seed.

## Setup the project
It's quick, few lines to install dependencies, and root packages, so we can import easily files from other folders.
```
pip install -r requirements.txt
pip install -e .        # makes `from src...` work from anywhere
```

## Log in to the school GPU server
**Step 1 — Log in**
```bash
cd ~/.ssh/<your-email>
ssh -o ServerAliveInterval=60 -L 2222:localhost:2222 -F config.txt container -t 2222:22
```
Password = your email password, then type `1` and your container number. Keep this terminal open.

**Step 2 — VS Code on the server** (extension *Remote - SSH*):
1. Once: `⌘,` → search `remote.SSH.configFile` → paste `~/.ssh/<your-email>/config.txt`
2. `⌘⇧P` → *Remote-SSH: Connect to Host* → `127.0.0.1` (platform: Linux)

**Step 3 — Share live with the team** (extension *Live Share*):
1. Click *Live Share* in the bottom bar → sign in → the link is copied → send it
2. Teammates: `⌘⇧P` → *Live Share: Join* → paste the link
3. To share a terminal: Live Share panel → *Share Terminal* (read-only or read/write)

# Audio Deepfake Detection — Project Process

Consolidated pipeline combining the 3-model plan (MLP baseline, CNN, wav2vec2) with the
agreed adjustments: RNN coverage, class imbalance handling, and correct use of
`system_id` / `speaker_id`.

## 1. Load the data
Load `Bisher/ASVspoof_2019_LA` (train/validation/test, already split with disjoint speakers).

## 2. Sanity checks (before any training)
- Verify no `speaker_id` appears in more than one split (data leakage check)
- Compute bonafide/spoof proportions per split → confirm the imbalance 

## 3. Audio preprocessing (common to all models except wav2vec2)
- Resample to 16 kHz
- Pad/crop to a fixed duration (e.g. 4 sec)
- Amplitude normalization

DHRUV