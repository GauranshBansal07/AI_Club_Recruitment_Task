#!/usr/bin/env python3
"""
Speech Emotion Recognition — Live Inference Script
Usage: python predict.py <path_to_wav_file>
"""

import sys
import os
import numpy as np
import librosa
import torch
import torch.nn as nn

SR = 22050
DURATION = 3.0
N_MELS = 128
HOP_LENGTH = 512
N_FFT = 2048
MAX_LEN = 128
NUM_CLASSES = 8

EMOTION_MAP = {
    0: 'Neutral',
    1: 'Calm',
    2: 'Happy',
    3: 'Sad',
    4: 'Angry',
    5: 'Fearful',
    6: 'Disgust',
    7: 'Surprised'
}


class SER_CNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout(0.25)
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def preprocess_audio(filepath):
    y, _ = librosa.load(filepath, sr=SR)
    y_trimmed, _ = librosa.effects.trim(y, top_db=25)

    target_len = int(SR * DURATION)
    if len(y_trimmed) < target_len:
        y_trimmed = np.pad(y_trimmed, (0, target_len - len(y_trimmed)))
    else:
        y_trimmed = y_trimmed[:target_len]

    mel_spec = librosa.feature.melspectrogram(
        y=y_trimmed, sr=SR, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)

    if log_mel.shape[1] < MAX_LEN:
        log_mel = np.pad(log_mel, ((0, 0), (0, MAX_LEN - log_mel.shape[1])),
                         mode='constant', constant_values=log_mel.min())
    else:
        log_mel = log_mel[:, :MAX_LEN]

    return log_mel


def predict(filepath, model_path='best_model.pth', norm_path='norm_stats.npz'):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, model_path) if not os.path.isabs(model_path) else model_path
    norm_path = os.path.join(script_dir, norm_path) if not os.path.isabs(norm_path) else norm_path

    if not os.path.exists(filepath):
        print(f"Error: File not found: {filepath}")
        sys.exit(1)
    if not os.path.exists(model_path):
        print(f"Error: Model weights not found: {model_path}")
        sys.exit(1)
    if not os.path.exists(norm_path):
        print(f"Error: Normalization stats not found: {norm_path}")
        sys.exit(1)

    stats = np.load(norm_path)
    mean, std = float(stats['mean']), float(stats['std'])

    mel = preprocess_audio(filepath)
    mel_norm = (mel - mean) / std

    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    model = SER_CNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    input_tensor = torch.tensor(mel_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(probs.argmax())
    pred_emotion = EMOTION_MAP[pred_idx]
    confidence = probs[pred_idx] * 100

    print(f"\n{'='*50}")
    print(f"  Speech Emotion Recognition — Prediction")
    print(f"{'='*50}")
    print(f"  File:       {os.path.basename(filepath)}")
    print(f"  Emotion:    {pred_emotion}")
    print(f"  Confidence: {confidence:.1f}%")
    print(f"{'='*50}")
    print(f"\n  All class probabilities:")
    for i in range(NUM_CLASSES):
        bar = '#' * int(probs[i] * 30)
        marker = ' <--' if i == pred_idx else ''
        print(f"    {EMOTION_MAP[i]:12s}: {probs[i]*100:5.1f}% {bar}{marker}")
    print()

    return pred_emotion, confidence


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_wav_file>")
        sys.exit(1)

    predict(sys.argv[1])
