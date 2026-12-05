"""test EER when the silence at the start and end of each clip is removed.

if a model used the silence to decide, its EER goes up compared to scripts.evaluate_model.
same silence rule as scripts.baseline_silence: a sample is silence if |amplitude| <= threshold.

python -m scripts.evaluate_trimmed --model lstm --run-name lstm
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data import load_splits, read_waveform, fixed_length, ASVspoofDataset
from src.models import MODELS, build_model, get_hyperparams
from src.train import collect_predictions, DEVICE
from src.metrics import compute_eer, per_attack_eer


def trim_silence(waveform, threshold):
    # keep from the first to the last sample louder than the threshold
    is_sound = waveform.abs() > threshold
    if not is_sound.any():
        return waveform
    sound_idx = is_sound.nonzero()
    return waveform[sound_idx[0].item(): sound_idx[-1].item() + 1]


class TrimmedDataset(ASVspoofDataset):
    """same as ASVspoofDataset, but the silence is removed before cutting to 4 s."""

    def __init__(self, hf_split, duration_s=4.0, threshold=0.01):
        super().__init__(hf_split, duration_s)
        self.threshold = threshold

    def __getitem__(self, idx):
        example = self.hf_split[idx]
        waveform = trim_silence(read_waveform(example["audio"]), self.threshold)
        waveform, mask = fixed_length(waveform, self.duration_s)

        return {
            "waveform": waveform,
            "attention_mask": mask,
            "label": torch.tensor(example["key"], dtype=torch.long),
            "audio_file_name": example["audio_file_name"],
            "system_id": example["system_id"],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--threshold", type=float, default=0.01)
    args = parser.parse_args()

    # trained model, same checkpoint as scripts.evaluate_model
    checkpoint_path = Path("checkpoints") / args.run_name / "model.pt"
    model = build_model(args.model)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE, weights_only=True))
    print(f"model loaded from {checkpoint_path} | silence threshold: {args.threshold}")

    # test split, silence removed
    splits = load_splits()
    test_loader = DataLoader(
        TrimmedDataset(splits["test"], duration_s=4.0, threshold=args.threshold),
        batch_size=get_hyperparams(args.model)["batch_size"], shuffle=False, num_workers=4,
    )

    labels, scores, system_ids = collect_predictions(model, test_loader, desc="test trimmed")

    eer, threshold = compute_eer(labels.numpy(), scores.numpy())
    print(f"\nEER on TEST without silence: {eer:.4f} (decision threshold: {threshold:.4f})")

    print("\nEER per attack:")
    per_attack = per_attack_eer(labels.numpy(), scores.numpy(), system_ids)
    for attack_id, attack_eer in per_attack.items():
        print(f"  {attack_id} : {attack_eer:.4f}")


if __name__ == "__main__":
    main()
