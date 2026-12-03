"""
[2] Deep Autoencoder
=====================
A symmetric fully-connected deep autoencoder implemented in PyTorch.
The bottleneck layer serves both as a compressor (for reconstruction-error
based anomaly scoring) and as the latent representation subsequently
consumed by MiniBatchKMeans clustering.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class DeepAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 16,
                 hidden_dims=(128, 64)):
        super().__init__()
        h1, h2 = hidden_dims

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1), nn.BatchNorm1d(h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.BatchNorm1d(h2), nn.ReLU(),
            nn.Linear(h2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2), nn.BatchNorm1d(h2), nn.ReLU(),
            nn.Linear(h2, h1), nn.BatchNorm1d(h1), nn.ReLU(),
            nn.Linear(h1, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


def train_autoencoder(X_train: np.ndarray, input_dim: int, latent_dim: int = 16,
                       hidden_dims=(128, 64), epochs: int = 60, batch_size: int = 256,
                       lr: float = 1e-3, weight_decay: float = 1e-5,
                       val_split: float = 0.1, patience: int = 8,
                       device: str = None, artifacts_dir: str = "models",
                       seed: int = 42):
    """Trains the deep autoencoder with early stopping on a held-out slice
    of the (mostly-normal) AE training set."""
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    n_val = max(1, int(len(X_train) * val_split))
    X_tr, X_val = X_train[:-n_val], X_train[-n_val:]

    train_ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = DeepAutoencoder(input_dim, latent_dim, hidden_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    patience_ctr = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon, _ = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                recon, _ = model(batch)
                val_losses.append(criterion(recon, batch).item())

        tr_loss = float(np.mean(train_losses))
        va_loss = float(np.mean(val_losses)) if val_losses else tr_loss
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        print(f"[Autoencoder] Epoch {epoch:03d}/{epochs} | train_loss={tr_loss:.5f} "
              f"| val_loss={va_loss:.5f}")

        if va_loss < best_val - 1e-6:
            best_val = va_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"[Autoencoder] Early stopping at epoch {epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    os.makedirs(artifacts_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(artifacts_dir, "autoencoder.pt"))
    config = {"input_dim": input_dim, "latent_dim": latent_dim, "hidden_dims": list(hidden_dims)}
    with open(os.path.join(artifacts_dir, "autoencoder_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    return model, history, device


def load_autoencoder(artifacts_dir: str = "models", device: str = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(os.path.join(artifacts_dir, "autoencoder_config.json")) as f:
        config = json.load(f)
    model = DeepAutoencoder(config["input_dim"], config["latent_dim"], tuple(config["hidden_dims"]))
    model.load_state_dict(torch.load(os.path.join(artifacts_dir, "autoencoder.pt"), map_location=device))
    model.to(device)
    model.eval()
    return model, device


def sweep_latent_dim(X_ae_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
                      input_dim: int, latent_grid=(4, 8, 16, 32, 64), **train_kwargs):
    """Trains one AE per candidate latent dimension and selects the one that
    BEST SEPARATES normal vs. attack reconstruction error on validation
    (via ROC-AUC), rather than the one with lowest raw reconstruction loss.
    Lowest loss is not the right criterion: an overly expressive latent
    space can reconstruct attacks just as well as normal traffic, which
    minimizes loss but destroys the anomaly signal.
    """
    from sklearn.metrics import roc_auc_score
    from src.reconstruction_error import compute_reconstruction_error

    results = []
    best = {"auc": -1.0, "latent_dim": latent_grid[0], "model": None, "history": None, "device": None}

    for ld in latent_grid:
        print(f"\n[Latent Sweep] Training AE with latent_dim={ld}")
        model, history, device = train_autoencoder(
            X_ae_train, input_dim=input_dim, latent_dim=ld, **train_kwargs)
        val_err = compute_reconstruction_error(model, X_val, device)
        val_auc = roc_auc_score(y_val, val_err) if len(set(y_val)) > 1 else float("nan")
        results.append({"latent_dim": ld, "val_roc_auc": val_auc,
                         "final_val_loss": history["val_loss"][-1] if history["val_loss"] else None})
        print(f"[Latent Sweep] latent_dim={ld} -> val ROC-AUC={val_auc:.4f}")
        if val_auc > best["auc"]:
            best = {"auc": val_auc, "latent_dim": ld, "model": model, "history": history, "device": device}

    print(f"\n[Latent Sweep] Best latent_dim={best['latent_dim']} (val ROC-AUC={best['auc']:.4f})")
    return best["model"], best["history"], best["device"], best["latent_dim"], results
