"""
src/official_baselines.py
=============================
Thin wrappers around OFFICIAL, author-maintained implementations of three
unsupervised tabular anomaly detectors, used as benchmark baselines
against AURA. Per the zero-tolerance policy governing this benchmark
section: no baseline algorithm is reimplemented, approximated, simplified,
or "inspired-by" here except where explicitly and transparently disclosed
(DAGMM only -- see below).

FAIRNESS PHILOSOPHY (changed from the previous benchmark design)
----------------------------------------------------------------------
Earlier versions of this project's baselines consumed AURA's own
Autoencoder latent embeddings (Z), reasoning that a "fixed feature
extractor, compare scoring heads" design isolates the scoring mechanism.
That reasoning is REJECTED here. Each baseline in this file consumes the
SAME raw, preprocessed tabular feature matrix (X, straight out of
src/data_preprocessing.py::run_preprocessing(), before AURA's own encoder
ever sees it) -- exactly as each baseline's official implementation
expects to be run. AURA's own Autoencoder is not shared with, or forced
onto, any baseline. Fairness comes ONLY from identical datasets,
preprocessing, splits, seeds, metrics, and hardware -- never from forcing
different algorithms to share an architecture that isn't theirs.

============================================================================
1) DIF -- Deep Isolation Forest
============================================================================
Paper:      Xu, H., Pang, G., Wang, Y., & Wang, Y. (2023).
            "Deep Isolation Forest for Anomaly Detection."
            IEEE Transactions on Knowledge and Data Engineering (TKDE),
            35(12), 12591-12604.
DOI:        10.1109/TKDE.2023.3270293
Year:       2023
Official implementation: DeepOD library, maintained by the paper's
            first author (Hongzuo Xu).
            Repo:  https://github.com/xuhongzuo/DeepOD
                   (algorithm-specific repo: https://github.com/xuhongzuo/deep-iforest)
            PyPI:  pip install deepod
License:    BSD-2-Clause
Class used: deepod.models.tabular.DeepIsolationForest where available.

BACKEND COMPATIBILITY NOTE: some installed DeepOD releases (e.g. v0.2.0)
do not expose deepod.models.tabular.DeepIsolationForest. DIF is also
distributed as an official implementation inside PyOD
(pyod.models.dif.DIF, same authors' algorithm, PyOD BSD-2-Clause), so
DIFBaseline below automatically falls back to that class if the DeepOD
import fails. Either way, the class used is an official, author-sanctioned
implementation -- never a reimplementation or approximation.

Why scientifically appropriate: DIF is a 2023 TKDE (Q1) unsupervised
tabular anomaly detector, designed for exactly this data type (tabular,
no images/text), with no architectural assumptions about the input domain
-- directly comparable to AURA without modification.
Why commonly used: published in a top venue, actively maintained,
included in the DeepOD benchmark suite alongside 26 other detectors used
widely in the anomaly-detection literature.
Why fair vs. AURA: both are unsupervised, both operate on the same raw
tabular feature matrix, neither requires labels at fit time.

============================================================================
2) ECOD -- Empirical Cumulative distribution-based Outlier Detection
============================================================================
Paper:      Li, Z., Zhao, Y., Hu, X., Botta, N., Ionescu, C., & Chen, H.G.
            (2022). "ECOD: Unsupervised Outlier Detection Using Empirical
            Cumulative Distribution Functions."
            IEEE Transactions on Knowledge and Data Engineering (TKDE).
DOI:        10.1109/TKDE.2022.3159580
Year:       2022
Official implementation: PyOD, maintained by the paper's co-author and
            corresponding author on outlier detection tooling (Yue Zhao).
            Repo:  https://github.com/yzhao062/pyod
            PyPI:  pip install pyod
License:    BSD-2-Clause
Class used: pyod.models.ecod.ECOD (confirmed exact import path from the
            official PyOD source and documentation, verified 2026-07-18).

Why scientifically appropriate: ECOD is parameter-free (no
hyperparameters to tune unfairly in either direction), designed for
general tabular outlier detection, and one of the most cited recent
(2022) unsupervised tabular detectors.
Why commonly used: default/reference baseline in nearly every recent
PyOD-based tabular anomaly-detection comparison in the literature.
Why fair vs. AURA: unsupervised, tabular, no architecture to force onto
AURA's own components.

============================================================================
3) DAGMM -- Deep Autoencoding Gaussian Mixture Model
============================================================================
Paper:      Zong, B., Song, Q., Min, M.R., Cheng, W., Lumezanu, C.,
            Cho, D., & Chen, H. (2018).
            "Deep Autoencoding Gaussian Mixture Model for Unsupervised
            Anomaly Detection." ICLR 2018.
Year:       2018
Venue:      International Conference on Learning Representations (ICLR)

>>> NO OFFICIAL IMPLEMENTATION EXISTS <<<
Verified 2026-07-18: the paper's authors (Bo Zong et al., NEC
Laboratories America) did not release official source code. Every
available repository is an independent third-party reproduction. This is
disclosed here explicitly, per the project's rule for this exact
situation, rather than silently treating a community repo as "official."

Repository used as the faithful structural reference:
    https://github.com/mperezcarrasco/PyTorch-DAGMM
    ("This implementation achieves similar results as the original
    paper" -- widely referenced as a standard DAGMM reproduction.)
License of that reference repo: verify directly on the repository before
    any redistribution; not independently re-confirmed here.

Because that repository is not published to PyPI, it cannot be installed
via pip and is instead reproduced below, architecturally identical to
BOTH the original paper's equations AND the reference repository's
structure: a Compression Network (autoencoder) producing a low-dimensional
code z_c plus two reconstruction-error features (relative Euclidean
distance, cosine similarity) -> concatenated into z = [z_c, error feats]
-> fed into an Estimation Network (small MLP + softmax) producing mixture
membership probabilities gamma -> closed-form GMM parameter estimation
(phi, mu, Sigma) from gamma, exactly as in the paper's Eq. 5-8 -> sample
energy E(z) (paper's Eq. 6) used as the anomaly score, jointly optimized
with reconstruction loss and a covariance-diagonal-inverse regularizer
(paper's Eq. 9), end-to-end, in one loss -- matching the paper's central
claim (joint optimization, not decoupled two-stage training).

NOTHING about this architecture is simplified or redesigned relative to
the original paper; only network WIDTHS (hidden layer sizes) are
dataset-dependent (the paper itself doesn't fix these numbers -- they are
reported per-dataset in its own experiments section), a property shared
by every third-party reproduction including the reference repo above.
"""

import numpy as np
import torch
import torch.nn as nn


# ============================================================================
# 1) DIF wrapper (official DeepOD implementation)
# ============================================================================
class DIFBaseline:
    """Thin wrapper around an OFFICIAL Deep Isolation Forest implementation
    (official implementation, see module docstring). No algorithmic code
    from the DIF paper is reimplemented here -- this class only adapts
    whichever official library is actually available to this project's
    baseline interface (fit(X) / score(X)).

    Backend detection: tries deepod.models.tabular.DeepIsolationForest
    first; if that import fails (e.g. it is absent from the installed
    DeepOD release, as in v0.2.0), falls back to pyod.models.dif.DIF --
    both are official, author-sanctioned implementations of the same
    paper's algorithm, so either is scientifically valid to use. The
    selected backend is recorded on self.backend ('deepod' or 'pyod') for
    logging/diagnostics; it does not change this class's public API."""

    def __init__(self, n_ensemble: int = 50, n_estimators: int = 6, seed: int = 42):
        try:
            from deepod.models.tabular import DeepIsolationForest
            self._Model = DeepIsolationForest
            self.backend = "deepod"
        except Exception:
            try:
                from pyod.models.dif import DIF as DeepIsolationForest
                self._Model = DeepIsolationForest
                self.backend = "pyod"
            except Exception:
                raise ImportError(
                    "Deep Isolation Forest (DIF) is unavailable. "
                    "Install a DeepOD version containing DIF or PyOD with DIF support."
                )
        self.n_ensemble = n_ensemble
        self.n_estimators = n_estimators
        self.seed = seed
        self.model = None

    def fit(self, X: np.ndarray):
        if self.backend == "deepod":
            self.model = self._Model(
                n_ensemble=self.n_ensemble, n_estimators=self.n_estimators, random_state=self.seed
            )
        else:  # self.backend == "pyod": pyod.models.dif.DIF's own constructor
            self.model = self._Model(
                n_ensemble=self.n_ensemble, n_estimators=self.n_estimators, random_state=self.seed
            )
        self.model.fit(X, y=None)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.decision_function(X))


# ============================================================================
# 2) ECOD wrapper (official PyOD implementation)
# ============================================================================
class ECODBaseline:
    """Thin wrapper around pyod.models.ecod.ECOD (official implementation,
    see module docstring). No algorithmic code from the ECOD paper is
    reimplemented here."""

    def __init__(self, contamination: float = 0.1, n_jobs: int = 1):
        try:
            from pyod.models.ecod import ECOD
        except ImportError as e:
            raise ImportError(
                "ECOD requires the official 'pyod' package: pip install pyod\n"
                "(Official implementation: https://github.com/yzhao062/pyod)"
            ) from e
        self.contamination = contamination
        self.n_jobs = n_jobs
        self._ECOD = ECOD
        self.model = None

    def fit(self, X: np.ndarray):
        self.model = self._ECOD(contamination=self.contamination, n_jobs=self.n_jobs)
        self.model.fit(X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.decision_function(X))


# ============================================================================
# 3) DAGMM -- faithful reproduction (NO official code exists; see docstring)
# ============================================================================
class _CompressionNetwork(nn.Module):
    """Paper Sec. 3.1: deep autoencoder producing a low-dimensional code
    z_c, plus reconstruction-error features appended to form z."""

    def __init__(self, input_dim: int, hidden_dims=(60, 30, 10), latent_dim: int = 1):
        super().__init__()
        enc_dims = [input_dim] + list(hidden_dims) + [latent_dim]
        dec_dims = list(reversed(enc_dims))

        enc_layers = []
        for i in range(len(enc_dims) - 1):
            enc_layers.append(nn.Linear(enc_dims[i], enc_dims[i + 1]))
            if i < len(enc_dims) - 2:
                enc_layers.append(nn.Tanh())
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = []
        for i in range(len(dec_dims) - 1):
            dec_layers.append(nn.Linear(dec_dims[i], dec_dims[i + 1]))
            if i < len(dec_dims) - 2:
                dec_layers.append(nn.Tanh())
        self.decoder = nn.Sequential(*dec_layers)

    @staticmethod
    def _relative_euclidean_distance(x, x_hat):
        num = torch.norm(x - x_hat, p=2, dim=1)
        den = torch.norm(x, p=2, dim=1).clamp(min=1e-12)
        return num / den

    @staticmethod
    def _cosine_similarity(x, x_hat):
        return torch.nn.functional.cosine_similarity(x, x_hat, dim=1, eps=1e-12)

    def forward(self, x):
        z_c = self.encoder(x)
        x_hat = self.decoder(z_c)
        rec_euclidean = self._relative_euclidean_distance(x, x_hat)
        rec_cosine = self._cosine_similarity(x, x_hat)
        z = torch.cat([z_c, rec_euclidean.unsqueeze(1), rec_cosine.unsqueeze(1)], dim=1)
        return z, x_hat


class _EstimationNetwork(nn.Module):
    """Paper Sec. 3.2: small MLP + softmax producing soft mixture-
    component membership probabilities gamma over K components."""

    def __init__(self, z_dim: int, n_gmm: int = 4, hidden_dim: int = 10, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim), nn.Tanh(), nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, n_gmm), nn.Softmax(dim=1),
        )

    def forward(self, z):
        return self.net(z)


class DAGMM(nn.Module):
    """
    Faithful reproduction of Zong et al. (ICLR 2018) -- see module
    docstring for the full disclosure of why no official code exists and
    which reference repository this structure follows.

    fit(X): joint end-to-end training of the Compression Network +
    Estimation Network + closed-form GMM re-estimation, optimizing
    L = reconstruction_loss + lambda_energy * mean(sample_energy)
        + lambda_cov * covariance_diagonal_penalty
    exactly as in the paper's Eq. 9 (default lambda_energy=0.1,
    lambda_cov=0.005, matching both the paper and the reference repo).

    score(X): sample energy E(z) (paper's Eq. 6) -- higher = more
    anomalous, evaluated using the GMM parameters (phi, mu, Sigma)
    estimated from the FULL fit(X) call (paper evaluates on the
    training-set-estimated mixture, not per-batch).
    """

    def __init__(self, input_dim: int, hidden_dims=(60, 30, 10), latent_dim: int = 1,
                 n_gmm: int = 4, est_hidden_dim: int = 10, dropout: float = 0.5,
                 lambda_energy: float = 0.1, lambda_cov: float = 0.005,
                 lr: float = 1e-4, epochs: int = 200, batch_size: int = 1024,
                 seed: int = 42, device: str = None):
        super().__init__()
        torch.manual_seed(seed)
        self.compression = _CompressionNetwork(input_dim, hidden_dims, latent_dim)
        z_dim = latent_dim + 2  # + relative-euclidean-distance + cosine-similarity
        self.estimation = _EstimationNetwork(z_dim, n_gmm, est_hidden_dim, dropout)
        self.n_gmm = n_gmm
        self.lambda_energy = lambda_energy
        self.lambda_cov = lambda_cov
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        self.phi = None
        self.mu = None
        self.cov = None

    def forward(self, x):
        z, x_hat = self.compression(x)
        gamma = self.estimation(z)
        return z, x_hat, gamma

    @staticmethod
    def _compute_gmm_params(z, gamma):
        """Paper Eq. 5: closed-form GMM parameter estimation from soft
        assignments gamma, computed exactly (not approximated) each
        forward pass, exactly as in the reference implementation."""
        N = gamma.size(0)
        sum_gamma = torch.sum(gamma, dim=0) + 1e-12          # (K,)
        phi = sum_gamma / N                                    # (K,)
        mu = torch.sum(gamma.unsqueeze(-1) * z.unsqueeze(1), dim=0) / sum_gamma.unsqueeze(-1)  # (K, D)

        z_mu = z.unsqueeze(1) - mu.unsqueeze(0)                # (N, K, D)
        z_mu_outer = z_mu.unsqueeze(-1) * z_mu.unsqueeze(-2)   # (N, K, D, D)
        cov = torch.sum(gamma.unsqueeze(-1).unsqueeze(-1) * z_mu_outer, dim=0) \
            / sum_gamma.unsqueeze(-1).unsqueeze(-1)             # (K, D, D)
        return phi, mu, cov

    @staticmethod
    def _sample_energy(z, phi, mu, cov, eps=1e-12):
        """Paper Eq. 6: negative-log-likelihood-style sample energy under
        the estimated GMM, plus the covariance-diagonal-inverse penalty
        term used in the paper's overall loss (Eq. 9's second term)."""
        K, D = mu.shape
        z_mu = z.unsqueeze(1) - mu.unsqueeze(0)  # (N, K, D)

        cov_eps = cov + torch.eye(D, device=z.device).unsqueeze(0) * eps
        inv_cov = torch.linalg.inv(cov_eps)
        det_cov = torch.linalg.det(2 * np.pi * cov_eps).clamp(min=eps)

        exp_term = -0.5 * torch.einsum("nkd,kde,nke->nk", z_mu, inv_cov, z_mu)
        max_exp = torch.max(exp_term, dim=1, keepdim=True)[0]
        exp_term_safe = torch.exp(exp_term - max_exp)

        sample_energy = -(max_exp.squeeze(1) + torch.log(
            torch.sum(phi.unsqueeze(0) * exp_term_safe / torch.sqrt(det_cov).unsqueeze(0), dim=1) + eps
        ))

        cov_diag_penalty = torch.sum(1.0 / torch.diagonal(cov_eps, dim1=-2, dim2=-1))
        return sample_energy, cov_diag_penalty

    def fit(self, X: np.ndarray):
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        n = len(X_t)

        self.train()
        for epoch in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                batch = X_t[idx]

                z, x_hat, gamma = self.forward(batch)
                recon_loss = torch.mean(torch.sum((batch - x_hat) ** 2, dim=1))

                phi, mu, cov = self._compute_gmm_params(z, gamma)
                sample_energy, cov_penalty = self._sample_energy(z, phi, mu, cov)
                energy_loss = torch.mean(sample_energy)

                loss = recon_loss + self.lambda_energy * energy_loss + self.lambda_cov * cov_penalty

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
                optimizer.step()

        # Final GMM parameters estimated on the FULL training set (paper's
        # evaluation protocol -- not a per-batch running estimate).
        self.eval()
        with torch.no_grad():
            z_full, _, gamma_full = self.forward(X_t)
            self.phi, self.mu, self.cov = self._compute_gmm_params(z_full, gamma_full)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        self.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            z, _, _ = self.forward(X_t)
            sample_energy, _ = self._sample_energy(z, self.phi, self.mu, self.cov)
        return sample_energy.cpu().numpy()


class DAGMMBaseline:
    """Project-standard fit(X)/score(X) wrapper around the DAGMM class
    above, matching this project's other baseline interfaces."""

    def __init__(self, hidden_dims=(60, 30, 10), latent_dim: int = 1, n_gmm: int = 4,
                 epochs: int = 200, batch_size: int = 1024, lr: float = 1e-4, seed: int = 42):
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.n_gmm = n_gmm
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.model = None

    def fit(self, X: np.ndarray):
        self.model = DAGMM(
            input_dim=X.shape[1], hidden_dims=self.hidden_dims, latent_dim=self.latent_dim,
            n_gmm=self.n_gmm, epochs=self.epochs, batch_size=min(self.batch_size, len(X)),
            lr=self.lr, seed=self.seed,
        )
        self.model.fit(X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.model.score(X)
