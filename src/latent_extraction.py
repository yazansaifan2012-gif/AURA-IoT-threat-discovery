"""
[4] Latent Representation Extraction
======================================
Extracts the autoencoder's bottleneck embeddings for downstream clustering.
These embeddings capture a compressed, non-linear summary of network
behaviour, which is far more clustering-friendly than raw high-dimensional
features.
"""

import numpy as np
import torch


@torch.no_grad()
def extract_latent(model, X: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
    model.eval()
    latents = []
    for i in range(0, len(X), batch_size):
        batch = torch.tensor(X[i:i + batch_size], dtype=torch.float32).to(device)
        _, z = model(batch)
        latents.append(z.cpu().numpy())
    return np.concatenate(latents, axis=0)
