from pathlib import Path
from functools import lru_cache
import time
import subprocess
import json

import numpy as np
import torch
import torchaudio

from src.data import fixed_length, SAMPLE_RATE
from src.models import build_model

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DURATION = 4.0

MODEL_CONFIGS = {
    'CNN 2D': {'architecture': 'cnn2d', 'checkpoint': ROOT / 'checkpoints/cnn2d/model.pt', 'threshold': 0.0},
    'Wav2Vec2 V1': {'architecture': 'wav2vec2', 'checkpoint': ROOT / 'checkpoints/wav2vec2/model.pt', 'threshold': 0.0},
    'Wav2Vec2 V3': {'architecture': 'wav2vec2', 'checkpoint': ROOT / 'checkpoints/wav2vec2_full_asvspoof/model.pt', 'threshold': 6.529995441436768},
}


def decode_audio(audio_path):
    """Decode the first audio stream to float32, preserving sample rate and channels."""
    try:
        probe = subprocess.run([
            'ffprobe', '-v', 'error', '-select_streams', 'a:0',
            '-show_entries', 'stream=sample_rate,channels', '-of', 'json', str(audio_path)
        ], capture_output=True, check=True, timeout=30)
        streams = json.loads(probe.stdout)['streams']
        if not streams:
            raise ValueError('No audio stream found.')
        sample_rate = int(streams[0]['sample_rate'])
        channels = int(streams[0]['channels'])
        result = subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-i', str(audio_path),
            '-map', '0:a:0', '-vn', '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1'
        ], capture_output=True, check=True, timeout=60)
    except FileNotFoundError as e:
        raise ValueError('FFmpeg and ffprobe must be installed on the server.') from e
    except subprocess.CalledProcessError as e:
        raise ValueError(e.stderr.decode(errors='replace').strip() or 'Audio decoding failed.') from e
    except subprocess.TimeoutExpired as e:
        raise ValueError('Audio decoding timed out.') from e
    samples = np.frombuffer(result.stdout, dtype='<f4').copy()
    if samples.size == 0:
        raise ValueError('Empty audio file.')
    if channels > 1:
        samples = samples.reshape(-1, channels)
    return sample_rate, samples


@lru_cache(maxsize=3)
def load_model(model_name):
    config = MODEL_CONFIGS[model_name]
    model = build_model(config['architecture'])
    state_dict = torch.load(config['checkpoint'], map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    return model


def preprocess_audio(audio):
    sample_rate, samples = audio
    samples = np.asarray(samples)
    if np.issubdtype(samples.dtype, np.integer):
        info = np.iinfo(samples.dtype)
        scale = max(abs(int(info.min)), int(info.max))
        samples = samples.astype(np.float32) / scale
    else:
        samples = samples.astype(np.float32)
    waveform = torch.from_numpy(samples)
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=1)
    duration = waveform.numel() / sample_rate
    if duration < 0.5:
        raise ValueError('Please provide at least 0.5 seconds of audio.')
    if not torch.isfinite(waveform).all():
        raise ValueError('Invalid audio samples.')
    if waveform.abs().max().item() < 1e-5:
        raise ValueError('The audio appears to be silent.')
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, orig_freq=sample_rate, new_freq=SAMPLE_RATE)
    waveform, mask = fixed_length(waveform, duration_s=DURATION)
    return waveform.unsqueeze(0), mask.unsqueeze(0), duration, sample_rate


@torch.inference_mode()
def predict_audio(audio, model_name):
    if audio is None:
        raise ValueError('Please record or upload an audio file.')
    model = load_model(model_name)
    waveform, mask, duration, original_sr = preprocess_audio(audio)
    waveform = waveform.to(DEVICE)
    mask = mask.to(DEVICE)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    start = time.perf_counter()
    logits = model(waveform=waveform, attention_mask=mask)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    inference_time = time.perf_counter() - start
    logit = logits.item()
    threshold = MODEL_CONFIGS[model_name]['threshold']
    prediction = 'SPOOF' if logit >= threshold else 'BONAFIDE'
    return {
        'prediction': prediction, 'logit': logit, 'threshold': threshold,
        'margin': logit - threshold, 'duration': duration,
        'original_sample_rate': original_sr, 'processed_sample_rate': SAMPLE_RATE,
        'analyzed_duration': min(duration, DURATION), 'inference_time': inference_time,
        'device': str(DEVICE), 'model': model_name,
    }
