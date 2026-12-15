"""Lesson 05: tiny audio classifier — CNN on log-mel inputs (synthetic tones).

Concept: end-to-end loop — features -> model -> loss -> accuracy vs chance.
Use case: keyword spotting / sound classification prototypes.
Run: PYTHONPATH=. python -m lessons.05_tiny_classifier
"""
import torch
import torch.nn as nn
import torchaudio

from lessons.audio_data import tone_dataset


class ToneCNN(nn.Module):
    def __init__(self, n_classes=3, n_mels=40):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(), nn.Linear(16 * 16, 32), nn.ReLU(), nn.Linear(32, n_classes))

    def forward(self, mel_db):
        if mel_db.dim() == 3:  # (batch, mels, time) -> add channel dim
            mel_db = mel_db.unsqueeze(1)
        return self.net(mel_db)


def log_mel(x, sr=16000):
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_mels=40)(x)
    return torchaudio.transforms.AmplitudeToDB(top_db=80)(mel)


def train_tiny(epochs=30, seed=42):
    torch.manual_seed(seed)
    X, y = tone_dataset(n_per_class=40, seed=seed)
    feats = log_mel(X)
    n_train = int(0.8 * len(y))
    model = ToneCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(feats[:n_train]), y[:n_train])
        loss.backward(); opt.step()
    with torch.no_grad():
        acc = (model(feats[n_train:]).argmax(-1) == y[n_train:]).float().mean().item()
        train_acc = (model(feats[:n_train]).argmax(-1) == y[:n_train]).float().mean().item()
    return {"test_accuracy": round(float(acc), 4), "train_accuracy": round(float(train_acc), 4),
            "chance": round(1 / 3, 4)}


def main():
    print(train_tiny())


if __name__ == "__main__":
    main()
