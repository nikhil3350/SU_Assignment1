import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import Subset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import os

BASE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "../data/librispeech")
os.makedirs(os.path.join(BASE, "results"), exist_ok=True)


class DisentangledSpeakerNet(nn.Module):
    """
    Same architecture as train.py — must match for checkpoint loading.
    arXiv:2406.14559 reduced reproduction.
    """
    def __init__(self, n_mfcc=40, hidden_dim=128, embed_dim=64, num_speakers=40):
        super().__init__()
        self.rnn          = nn.GRU(n_mfcc, hidden_dim, batch_first=True)
        self.speaker_head = nn.Sequential(nn.Linear(hidden_dim, embed_dim), nn.ReLU())
        self.env_head     = nn.Sequential(nn.Linear(hidden_dim, embed_dim), nn.ReLU())
        self.classifier   = nn.Linear(embed_dim, num_speakers)

    def forward(self, x):
        _, h  = self.rnn(x)
        h     = h.squeeze(0)
        s_emb = self.speaker_head(h)
        e_emb = self.env_head(h)
        logits = self.classifier(s_emb)
        return s_emb, e_emb, logits


MFCC_TRANSFORM = torchaudio.transforms.MFCC(
    sample_rate=16000, n_mfcc=40,
    melkwargs={"n_mels": 40, "n_fft": 400, "hop_length": 160}
)


if __name__ == "__main__":
    # Load checkpoint
    ckpt_path = os.path.join(BASE, "results/checkpoint.pth")
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt      = torch.load(ckpt_path, map_location=device)
    NUM_SPEAKERS = ckpt["num_speakers"]

    model = DisentangledSpeakerNet(num_speakers=NUM_SPEAKERS).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Model loaded (num_speakers={NUM_SPEAKERS})")

    # Load eval subset
    dataset = torchaudio.datasets.LIBRISPEECH(DATA_DIR, url="test-clean", download=False)
    subset  = Subset(dataset, range(min(200, len(dataset))))

    # Extract speaker embeddings
    all_embeddings, all_labels = [], []
    spk2idx = {}
    with torch.no_grad():
        for waveform, sr, _, speaker_id, *_ in subset:
            wav = waveform.squeeze(0)
            if sr != 16000:
                wav = torchaudio.transforms.Resample(sr, 16000)(wav)
            mfcc = MFCC_TRANSFORM(wav).T.unsqueeze(0).to(device)
            s_emb, _, _ = model(mfcc)
            all_embeddings.append(s_emb.squeeze(0).cpu().numpy())
            if speaker_id not in spk2idx:
                spk2idx[speaker_id] = len(spk2idx)
            all_labels.append(spk2idx[speaker_id])

    embeddings = np.array(all_embeddings)
    labels     = np.array(all_labels)
    print(f"Embeddings shape: {embeddings.shape}")

    # ---- EER Calculation (pairwise cosine similarity) ----
    scores, y_true = [], []
    N = len(embeddings)
    for i in range(N):
        for j in range(i + 1, min(i + 20, N)):
            cos = np.dot(embeddings[i], embeddings[j]) / (
                  np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j]) + 1e-10)
            scores.append(cos)
            y_true.append(1 if labels[i] == labels[j] else 0)

    fpr, tpr, _ = roc_curve(y_true, scores)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)
    print(f"Equal Error Rate (EER): {eer * 100:.4f}%")

    # ---- Plots ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Q2 Evaluation — Nikhil Upadhye (B23CM1044)", fontsize=12)

    # ROC curve
    axes[0].plot(fpr, tpr, color="steelblue", label=f"ROC (EER={eer*100:.1f}%)")
    axes[0].plot([0, 1], [0, 1], "r--")
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curve (Speaker Verification)")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # t-SNE
    n_unique   = len(np.unique(labels))
    perplexity = min(30, len(embeddings) - 1)
    tsne       = TSNE(n_components=2, perplexity=perplexity, random_state=42, max_iter=1000)
    emb_2d     = tsne.fit_transform(embeddings)
    scatter    = axes[1].scatter(emb_2d[:, 0], emb_2d[:, 1], c=labels,
                                  cmap="tab20", s=20, alpha=0.7)
    axes[1].set_title(f"t-SNE of Speaker Embeddings ({n_unique} speakers)")
    axes[1].set_xlabel("Dim 1"); axes[1].set_ylabel("Dim 2")
    plt.colorbar(scatter, ax=axes[1], label="Speaker ID")

    plt.tight_layout()
    plot_path = os.path.join(BASE, "results/eer_tsne_plot.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Plot saved: {plot_path}")

    # Save EER result
    result_path = os.path.join(BASE, "results/eer_result.txt")
    with open(result_path, "w") as f:
        f.write(f"EER: {eer * 100:.4f}%\n")
        f.write(f"Num Speakers: {n_unique}\n")
        f.write(f"Num Pairs: {len(scores)}\n")
    print(f"EER result saved: {result_path}")
