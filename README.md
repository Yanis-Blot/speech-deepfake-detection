# Speech Deepfake Detection

We compare models that tell genuine speech apart from generated or manipulated speech. The main experiments use ASVspoof 2019 Logical Access (LA). PhonemeDF and ASVspoof 5 show how the trained models perform on other datasets.

The code includes an MLP for checking the pipeline, a 2D CNN, a bidirectional LSTM, and wav2vec 2.0. The evaluation notebooks contain the recorded results for the CNN and the wav2vec 2.0 runs.

## Where to start

| Location | What it contains |
| --- | --- |
| [notebooks/](notebooks/) | Dataset exploration, a pipeline walkthrough, and experiment results |
| [scripts/](scripts/) | Commands for training, evaluation, and diagnostics |
| [src/](src/) | Dataset loading, audio features, models, metrics, and inference |
| [results/](results/) | Training histories and validation EER |
| [app.py](app.py) | Gradio demo for uploaded or recorded audio |
| [download_dataset.py](download_dataset.py) | Downloads ASVspoof 2019 LA into the local dataset cache |

## Notebooks and results

| Notebook | What to look for |
| --- | --- |
| [Dataset exploration](notebooks/01_data_exploration.ipynb) | Audio format, class balance, speaker overlap, and attack types |
| [Pipeline walkthrough](notebooks/02_pipeline.ipynb) | How audio becomes a model input and how the training loop works |
| [CNN results](notebooks/03_cnn_results.ipynb) | Training curves, ROC curve, and EER by attack on ASVspoof 2019 LA |
| [wav2vec 2.0 V1 results](notebooks/04_wav2vec2_v1_results.ipynb) | ASVspoof 2019 LA results and a comparison with the CNN |
| [PhonemeDF with Chatterbox TTS](notebooks/05_phonemedf_chatterbox.ipynb) | CNN and V1 on paired genuine and generated clips |
| [PhonemeDF with V1 and V3](notebooks/06_phonemedf_v1_v3.ipynb) | V1 and V3 across several generators |
| [ASVspoof 5 with V1 and V3](notebooks/07_asvspoof5_v1_v3.ipynb) | V1 and V3 on a balanced sample of the test split |

Equal error rate (EER) is the main metric. Lower is better. On the ASVspoof 2019 LA test split, the saved outputs report **18.76% EER for the CNN** and **1.18% for V1**. Compare EERs on the same evaluation subset.

## Use the trained models

Use the Python environment that produced the checkpoints if you still have it. Run the following from the repository root to install the local code and download ASVspoof 2019 LA if the cache is missing.

```bash
python -m pip install -e .
python download_dataset.py
```

For a fresh environment, use `requirements.txt` as a reference. It contains CUDA package pins and a reference to an older checkout. Use PyTorch and torchaudio builds for your platform. Building the wav2vec 2.0 model also needs `transformers` and access to `facebook/wav2vec2-base`. The demo uses `gradio`.

| Run | Saved weights |
| --- | --- |
| 2D CNN | `checkpoints/cnn2d/model.pt` |
| wav2vec 2.0 V1 | `checkpoints/wav2vec2/model.pt` |
| wav2vec 2.0 V3 | `checkpoints/wav2vec2_full_asvspoof/model.pt` |

Keep the weights and local datasets in their existing directories. Run the standard ASVspoof 2019 LA test evaluation with the commands below.

```bash
python -m scripts.evaluate_asvspoof2019 --model cnn2d --run-name cnn2d
python -m scripts.evaluate_asvspoof2019 --model wav2vec2 --run-name wav2vec2
```

V3 used all three ASVspoof 2019 LA splits for training, including the test split. Its checkpoint was selected on PhonemeDF. Use the PhonemeDF or ASVspoof 5 notebook to evaluate V3 on separate audio. The extended PhonemeDF notebook excludes speakers in `data/phonemedf/checkpoint_selection.csv`.

The notebooks already contain saved outputs. If you rerun them, check the working directory in the setup cell. The walkthrough includes training cells. The extended PhonemeDF and ASVspoof 5 notebooks both write local test manifests.

## Train or run the demo

[train_asvspoof2019.py](scripts/train_asvspoof2019.py) trains one of the registered models on ASVspoof 2019 LA. Give a new run a unique `--run-name` to preserve earlier weights and histories.

[train_wav2vec2_v3.py](scripts/train_wav2vec2_v3.py) trains V3 and can resume from `last_checkpoint.pt`. It writes to a fixed directory under `checkpoints/`.

Start the demo with `python app.py` and open [Gradio locally](http://127.0.0.1:7860). The app shows the selected model's prediction, score, and decision threshold.
