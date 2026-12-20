r"""
exp11_core.py
=============
Numerical core of the AURA v6 "model variants" run (exp11_model_variants.py). NEW file; nothing
in the release is modified. Every function here is pure NumPy on score vectors that the caller
has already computed with the release's fitted components, so the variants share one fit.

Contents
  * seeded uniform draws          U ~ Uniform(0, 1], one independent stream per (seed, window, slot)
  * conformal p-values            deterministic (release, Eq. 5/9 of the paper) and smoothed:
                                  p = (#{ref > s} + U * (1 + #{ref == s})) / (n + 1)
  * PSpace                        component p-values against A, either mode, on (un)clipped signals
  * combine()                     fusion rules on component p-values: fisher, stouffer, cauchy, minp
  * search_rule_weights()         the release's simplex grid (step 0.1) and composite objective J,
                                  generalised to every fusion rule
  * mondrian_p()                  cluster-conditional (Mondrian) final calibration
  * aci_stream()                  adaptive conformal inference (Gibbs and Candes 2021) driven by a
                                  random audit of a fraction phi of the flows
  * make_surrogates()             synthetic anomalies built from benign V_sel rows only (AURA-U)
  * cluster_fpr_stats()           per-cluster benign FPR spread (conditional calibration diagnostic)

Validity notes (see fragments/method/method_additions.tex for the statements and proofs)
  - Smoothed final p-value: if T(x), T(b_1..b_m) are exchangeable and U is independent uniform,
    P[p_T <= alpha] = alpha exactly for every alpha in (0, 1), whatever the ties.
  - Smoothing the COMPONENT p-values only makes T(x) continuous almost surely; it is not needed for
    validity (the final step gives it), but it removes the "all flows above max(A) share one T"
    tie that silenced the single-evidence rule on CICIoT2023.
  - The uniform draws of a row depend only on (seed, window, slot, row position), never on the row's
    data, so the draws of the test flow and of B are i.i.d. and independent of the scores.
"""
import zlib
import numpy as np
from scipy.stats import norm as _norm

import aura_v5_core as core

COMPONENTS = core.COMPONENTS          # ("r", "c", "d", "x")
U_BASE = 51_103                       # namespace of the smoothing draws (fixed before any run)
AUDIT_BASE = 61_207                   # namespace of the ACI audit draws
SURR_BASE = 71_311                    # namespace of the surrogate-anomaly generator


# ----------------------------------------------------------------------------
# seeded draws
# ----------------------------------------------------------------------------
def _code(name):
    return int(zlib.crc32(str(name).encode("utf-8")) & 0x7FFFFFFF)


def uniform_draws(seed, window, slot, n):
    """n i.i.d. draws on (0, 1]; reproducible, independent across (seed, window, slot)."""
    rng = np.random.default_rng(np.random.SeedSequence([U_BASE, int(seed), _code(window), _code(slot)]))
    return 1.0 - rng.random(int(n))


# ----------------------------------------------------------------------------
# conformal p-values
# ----------------------------------------------------------------------------
def det_p(scores, ref_sorted):
    """Release rule: (1 + #{ref >= s}) / (n + 1)."""
    n = len(ref_sorted)
    ge = n - np.searchsorted(ref_sorted, scores, side="left")
    return (1.0 + ge) / (n + 1.0)


def smooth_p(scores, ref_sorted, u):
    """Randomised (smoothed) rule: (#{ref > s} + u * (1 + #{ref == s})) / (n + 1), u in (0, 1]."""
    n = len(ref_sorted)
    lo = np.searchsorted(ref_sorted, scores, side="left")
    hi = np.searchsorted(ref_sorted, scores, side="right")
    return ((n - hi) + u * (1.0 + (hi - lo))) / (n + 1.0)


def conformal_p(scores, ref_sorted, mode, u=None):
    if mode == "det":
        return det_p(scores, ref_sorted)
    if u is None:
        raise ValueError("smoothed p-values need draws u")
    return smooth_p(scores, ref_sorted, u)


class PSpace:
    """Component p-values against reference half A (oriented signals).
    mode 'det'   : release p-values (ties count as at least as extreme)
    mode 'smooth': randomised p-values, one uniform stream per (window, component)."""

    def __init__(self, raw_val, inv, ia, mode, seed, comps=COMPONENTS):
        self.inv, self.mode, self.seed, self.comps = dict(inv), mode, int(seed), tuple(comps)
        self.refA = {k: np.sort(self._o(raw_val[k], k)[ia]) for k in self.comps}
        self.n_A = int(len(ia))

    def _o(self, x, k):
        x = np.asarray(x, dtype=np.float64)
        return -x if self.inv[k] else x

    def pvals(self, raw, window):
        """raw: dict k -> scores of ALL rows of `window` (row positions define the draws)."""
        out = {}
        for k in self.comps:
            s = self._o(raw[k], k)
            u = uniform_draws(self.seed, window, "comp_" + k, len(s)) if self.mode == "smooth" else None
            out[k] = conformal_p(s, self.refA[k], self.mode, u)
        return out


def subset(pdict, idx):
    return {k: v[idx] for k, v in pdict.items()}


# ----------------------------------------------------------------------------
# fusion rules
# ----------------------------------------------------------------------------
P_FLOOR = 1e-300


def _clip_p(p, top=1.0 - 1e-12):
    return np.clip(np.asarray(p, dtype=np.float64), P_FLOOR, top)


def evidence(p, rule):
    """Per-component evidence (larger = more anomalous) for a fusion rule."""
    if rule in ("fisher", "minp"):
        return -np.log(_clip_p(p, 1.0))
    if rule == "stouffer":
        return _norm.isf(_clip_p(p))                       # Phi^{-1}(1 - p)
    if rule == "cauchy":
        pc = _clip_p(p)
        out = np.tan((0.5 - pc) * np.pi)
        tiny = pc < 1e-12
        out[tiny] = 1.0 / (pc[tiny] * np.pi)                # tan((1/2 - p) pi) ~ 1/(p pi) as p -> 0
        return out
    raise ValueError(rule)


def combine_evidence(E, rule, w):
    """E: dict k -> evidence (from evidence()); w: dict k -> weight (simplex)."""
    act = [k for k in COMPONENTS if w.get(k, 0.0) > 0.0]
    if not act:
        return np.zeros_like(next(iter(E.values())))
    if rule == "minp":           # weighted Bonferroni: T = -log min_k p_k / w_k  (MCDE / CoFIDS family)
        return np.max(np.vstack([E[k] + np.log(w[k]) for k in act]), axis=0)
    return sum(w[k] * E[k] for k in act)


def combine(pdict, rule, w):
    return combine_evidence({k: evidence(pdict[k], rule) for k in COMPONENTS if w.get(k, 0.0) > 0.0}, rule, w)


def one_hot(k):
    return {c: (1.0 if c == k else 0.0) for c in COMPONENTS}


def search_rule_weights(p_sel, y_sel, rule, active=COMPONENTS, seed=0, cap=200_000, step=0.1):
    """The release's weight search (core.search_weights): simplex grid in steps of 0.1, composite
    objective J of Eq. (3), same subsample, same strict-improvement tie rule, for any fusion rule.
    For rule='fisher' with the release p-values it returns exactly core.search_weights' weights."""
    sel = core._subsample(np.asarray(y_sel), cap, seed)
    yv = np.asarray(y_sel)[sel]
    E = {k: evidence(p_sel[k][sel], rule) for k in active}
    best, best_w = -np.inf, None
    for w in core.simplex_grid(list(active), step=step):
        s = combine_evidence(E, rule, w)
        val = core.composite(yv, s)
        if val > best + 1e-12:
            best, best_w = val, w
    return best_w, float(best)


# ----------------------------------------------------------------------------
# final calibration
# ----------------------------------------------------------------------------
def final_p(T, ref_sorted, mode, u=None):
    if len(ref_sorted) == 0:          # empty reference: smoothed p = U (valid, powerless); det p = 1
        return np.asarray(u, float).copy() if mode == "smooth" else np.ones(len(T))
    return conformal_p(T, ref_sorted, mode, u)


def mondrian_categories(assign_A, n_clusters, n_min):
    """Taxonomy fixed from reference half A only (never from B or test rows): a cluster with at
    least n_min flows in A is its own category; all other clusters form one merged category (-1).
    Returns cat_of_cluster (array, length n_clusters) and the list of own-category clusters."""
    cnt = np.bincount(np.asarray(assign_A, dtype=np.int64), minlength=n_clusters)
    own = [g for g in range(n_clusters) if cnt[g] >= n_min]
    cat = np.full(n_clusters, -1, dtype=np.int64)
    for g in own:
        cat[g] = g
    return cat, own


def mondrian_p(T_test, cat_test, T_B, cat_B, mode, u=None, fallback="merged"):
    """Cluster-conditional final p-value. fallback='merged': the merged category is calibrated on
    the B flows of the merged category (exact per-category validity); fallback='pooled': flows of
    the merged category are calibrated on all of B (no conditional guarantee for them)."""
    p = np.empty(len(T_test), dtype=np.float64)
    for c in np.unique(cat_test):
        m = cat_test == c
        if c == -1 and fallback == "pooled":
            ref = np.sort(T_B)
        else:
            ref = np.sort(T_B[cat_B == c])
        p[m] = final_p(T_test[m], ref, mode, None if u is None else u[m])
    return p


# ----------------------------------------------------------------------------
# adaptive conformal inference under drift
# ----------------------------------------------------------------------------
def aci_stream(p_stream, y_stream, alpha, gamma, phi, seed, alpha_clip=True):
    """Online alarm rule alarm_t = 1[p_t <= alpha_t] over a chronologically ordered stream.
    A uniform random audit selects each flow with probability phi, independently of the data;
    the analyst reveals the label of audited flows only. After an audited flow that is BENIGN,
        alpha_{t+1} = alpha_t + gamma * (alpha - err_t),   err_t = 1[p_t <= alpha_t]
    (Gibbs and Candes 2021, restricted to the benign feedback). alpha_t is not clipped in the
    recursion (as in the original); the decision uses min(max(alpha_t, 0), 1).
    Returns pred (stream order), dict of audit statistics."""
    n = len(p_stream)
    rng = np.random.default_rng(np.random.SeedSequence([AUDIT_BASE, int(seed), int(round(phi * 1e6))]))
    audited = rng.random(n) < phi
    y = np.asarray(y_stream).astype(int)
    fb = np.where(audited & (y == 0))[0]              # positions where feedback arrives (after the decision)
    alpha_seq = np.empty(n, dtype=np.float64)
    a_t, start = float(alpha), 0
    traj = []
    for pos in fb:
        alpha_seq[start:pos + 1] = a_t                # decisions up to and including pos use alpha_t
        err = 1.0 if p_stream[pos] <= min(max(a_t, 0.0), 1.0) else 0.0
        a_t = a_t + gamma * (alpha - err)
        traj.append(a_t)
        start = pos + 1
    alpha_seq[start:] = a_t
    thr = np.clip(alpha_seq, 0.0, 1.0) if alpha_clip else alpha_seq
    pred = (np.asarray(p_stream) <= thr).astype(int)
    traj = np.asarray(traj) if traj else np.asarray([alpha])
    return pred, {"n_audited": int(audited.sum()), "n_feedback": int(len(fb)), "alpha_end": float(a_t),
                  "alpha_min": float(traj.min()), "alpha_max": float(traj.max()),
                  "audit_fpr": float(np.mean(pred[fb])) if len(fb) else float("nan"),
                  "alpha_seq": alpha_seq}


# ----------------------------------------------------------------------------
# AURA-U: surrogate anomalies from benign rows only
# ----------------------------------------------------------------------------
def make_surrogates(X_benign, seed, max_benign=20_000, tail_frac=0.25, q=1.0):
    """
    Label-free surrogate validation set built ONLY from benign flows (no attack row is read).
      1. Shuffle the benign rows (seeded) and keep at most max_benign of them.
      2. Halve them: H1 is the benign class; H2 is the raw material of the synthetic anomalies, so
         that no synthetic row is a perturbed copy of a benign row of the same set.
      3. G1 (first half of H2), dependence-breaking anomalies: every feature column is permuted
         independently across the G1 rows. Marginals stay benign, the joint structure is destroyed
         (flows whose individual fields are each plausible but whose combination is not, as in
         protocol misuse or crafted packets).
      4. G2 (second half of H2), out-of-range anomalies: in every row a random subset of
         m ~ Uniform{1, ..., ceil(tail_frac * d)} features is replaced by a value beyond the benign
         range of that feature, hi_j + s_j * E or lo_j - s_j * E with equal probability,
         E ~ Exp(1), lo_j / hi_j the q-th / (100 - q)-th benign percentiles and
         s_j = max(hi_j - lo_j, sd_j, 0.1) (standardised units). This mimics volume, rate and
         size extremes of floods, scans and exfiltration in a few fields.
    Returns X_s, y_s (0 = H1 benign, 1 = synthetic), info.
    """
    X_benign = np.asarray(X_benign, dtype=np.float64)
    rng = np.random.default_rng(np.random.SeedSequence([SURR_BASE, int(seed)]))
    idx = rng.permutation(len(X_benign))[: int(max_benign)]
    Xb = X_benign[idx]
    h = len(Xb) // 2
    H1, H2 = Xb[:h], Xb[h:]
    g = len(H2) // 2
    G1 = H2[:g].copy()
    for j in range(G1.shape[1]):
        G1[:, j] = G1[rng.permutation(len(G1)), j]
    G2 = H2[g:].copy()
    d = Xb.shape[1]
    lo = np.percentile(Xb, q, axis=0)
    hi = np.percentile(Xb, 100.0 - q, axis=0)
    s = np.maximum.reduce([hi - lo, Xb.std(axis=0), np.full(d, 0.1)])
    m_max = max(1, int(np.ceil(tail_frac * d)))
    for i in range(len(G2)):
        m = int(rng.integers(1, m_max + 1))
        cols = rng.choice(d, size=m, replace=False)
        up = rng.random(m) < 0.5
        e = rng.exponential(1.0, size=m)
        G2[i, cols] = np.where(up, hi[cols] + s[cols] * e, lo[cols] - s[cols] * e)
    X_s = np.vstack([H1, G1, G2]).astype(np.float32)
    y_s = np.r_[np.zeros(len(H1), int), np.ones(len(G1) + len(G2), int)]
    return X_s, y_s, {"n_benign": int(len(H1)), "n_perm": int(len(G1)), "n_tail": int(len(G2)),
                      "tail_frac": float(tail_frac), "q": float(q)}


# ----------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------
def cluster_fpr_stats(pred, y, assign, alpha, min_benign=30):
    """Benign FPR per latent cluster (clusters with >= min_benign benign test flows)."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    vals = []
    for g in np.unique(assign):
        m = (assign == g) & (y == 0)
        if m.sum() >= min_benign:
            vals.append(float(pred[m].mean()))
    if not vals:
        return {"cat_fpr_min": np.nan, "cat_fpr_max": np.nan, "cat_fpr_maxdev": np.nan, "n_cat_eval": 0}
    v = np.asarray(vals)
    return {"cat_fpr_min": float(v.min()), "cat_fpr_max": float(v.max()),
            "cat_fpr_maxdev": float(np.max(np.abs(v - alpha))), "n_cat_eval": int(len(v))}


def n_unique(x):
    return int(len(np.unique(np.asarray(x))))
