import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from src.features import LogSTFT, N_FFT, time_mask_from_sample_mask


class SpoofLSTM(nn.Module):

    input_keys = ("waveform", "attention_mask")

    def __init__(self, hidden_size=64, num_layers=3, bidirectional=True, dropout=0.2):
        super().__init__()

        n_freq_bins = N_FFT // 2 + 1

        # apply Log-STFT
        self.extractor = LogSTFT()

        # LSTM architecture
        self.lstm = nn.LSTM(
            input_size=n_freq_bins,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        # classification head
        out_size = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Linear(out_size, 1)

    def forward(self, waveform, attention_mask):
        # spectrogram as a sequence of frames
        spectrum = self.extractor(waveform)

        # rows = time steps, columns = frequencies
        x = spectrum.transpose(1, 2)

        # read the real frames
        n_frames = x.shape[1]
        frame_mask = time_mask_from_sample_mask(attention_mask, n_frames=n_frames)
        lengths = frame_mask.sum(dim=1).clamp(min=1).cpu()

        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=n_frames)

        # masked mean over time, classification head
        m = frame_mask.unsqueeze(-1).float()
        pooled = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        logits = self.classifier(pooled).squeeze(-1)
        return logits
