import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm

BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "../data/librispeech")
os.makedirs(os.path.join(BASE, "results"), exist_ok=True)


class DisentangledSpeakerNet(nn.Module):
    """
    Reduced reproduction of:
    'Disentangled Representation Learning for Environment-agnostic Speaker Recognition'
    arXiv:2406.14559

    Dual-head GRU encoder with orthogonality loss for
    speaker/environment disentanglement.
    """
    def __init__(self, n_mfcc=40, hidden_dim=128, embed_dim=64, num_speakers=40):
        super().__init__()
        self.rnn          = nn.GRU(n_mfcc, hidden_dim, batch_first=True)
        self.speaker_head = nn.Sequential(nn.Linear(hidden_dim, embed_dim), nn.ReLU())
        self.env_head     = nn.Sequential(nn.Linear(hidden_dim, embed_dim), nn.ReLU())
        self.classifier   = nn.Linear(embed_dim, num_speakers)

    def forward(self, x):
        _, h = self.rnn(x)
        h     = h.squeeze(0)
        s_emb = self.speaker_head(h)
        e_emb = self.env_head(h)
        logits = self.classifier(s_emb)
        return s_emb, e_emb, logits


def orthogonality_loss(s_emb, e_emb):
    """Penalises cosine similarity between speaker and environment embeddings."""
    s_norm = s_emb / (s_emb.norm(dim=1, keepdim=True) + 1e-8)
    e_norm = e_emb / (e_emb.norm(dim=1, keepdim=True) + 1e-8)
    return (s_norm * e_norm).sum(dim=1).pow(2).mean()


MFCC_TRANSFORM = torchaudio.transforms.MFCC(
    sample_rate=16000, n_mfcc=40,
    melkwargs={"n_mels": 40, "n_fft": 400, "hop_length": 160}
)


def collate_fn(batch):
    feats, labels = [], []
    spk2idx = {}
    for waveform, sr, _, speaker_id, *_ in batch:
        wav = waveform.squeeze(0)
        if sr != 16000:
            wav = torchaudio.transforms.Resample(sr, 16000)(wav)
        feats.append(MFCC_TRANSFORM(wav).T)
        if speaker_id not in spk2idx:
            spk2idx[speaker_id] = len(spk2idx)
        labels.append(spk2idx[speaker_id])
    feats  = nn.utils.rnn.pad_sequence(feats, batch_first=True)
    labels = torch.tensor(labels, dtype=torch.long)
    return feats, labels


if __name__ == "__main__":
    # Hyperparameters
    NUM_SPEAKERS = 40
    EPOCHS       = 10
    BATCH_SIZE   = 16
    LR           = 1e-3
    ORTHO_WEIGHT = 0.1

    print("Loading dataset...")
    dataset = torchaudio.datasets.LIBRISPEECH(DATA_DIR, url="test-clean", download=False)
    subset  = Subset(dataset, range(min(400, len(dataset))))
    loader  = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True,
                         collate_fn=collate_fn, drop_last=True)
    print(f"Training with {NUM_SPEAKERS} speakers, {len(subset)} samples")

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model     = DisentangledSpeakerNet(num_speakers=NUM_SPEAKERS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    ce_fn     = nn.CrossEntropyLoss()

    loss_history, ortho_history = [], []

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss, epoch_ortho, count = 0, 0, 0
        for feats, labels in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            feats  = feats.to(device)
            labels = (labels % NUM_SPEAKERS).to(device)

            s_emb, e_emb, logits = model(feats)
            ce   = ce_fn(logits, labels)
            orth = orthogonality_loss(s_emb, e_emb)
            loss = ce + ORTHO_WEIGHT * orth

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss  += loss.item()
            epoch_ortho += orth.item()
            count += 1

        avg_loss  = epoch_loss  / count
        avg_ortho = epoch_ortho / count
        loss_history.append(avg_loss)
        ortho_history.append(avg_ortho)
        print(f"  Epoch {epoch+1}: Total Loss={avg_loss:.4f} | Ortho Loss={avg_ortho:.6f}")

    # Save checkpoint
    ckpt_path = os.path.join(BASE, "results/checkpoint.pth")
    torch.save({
        "epoch":       EPOCHS,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "num_speakers": NUM_SPEAKERS
    }, ckpt_path)
    print(f"Checkpoint saved: {ckpt_path}")

    # Plot training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Q2 Training — Nikhil Upadhye (B23CM1044)", fontsize=12)

    axes[0].plot(range(1, EPOCHS+1), loss_history, marker="o", color="steelblue")
    axes[0].set_title("Total Training Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(1, EPOCHS+1), ortho_history, marker="s", color="tomato")
    axes[1].set_title("Orthogonality Loss (Disentanglement)")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(BASE, "results/training_loss.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Training plot saved: {plot_path}")
