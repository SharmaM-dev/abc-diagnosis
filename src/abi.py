
import argparse
import glob
import hashlib
import os
import pickle as pkl
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import gammaln, psi
from scipy.stats import beta
from torch.utils.data import DataLoader, TensorDataset



# Shared helpers
OLB_CLASSES = ["OSCC", "atrophic_glossitis", "oral_mucocele"]


LN2 = np.log(2.0)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


def find_class_file(data_dir: str, cls: str, kind: str) -> str:
    """Locate the embedding file for a class; kind is 'generated' or 'patient'.

    Matching is case-insensitive and treats spaces and underscores alike.
    """
    suffix = {
        "generated": "generated_data_embeddings.pkl",
        "patient": "patient_desc_embeddings.pkl",
    }[kind]

    def norm(s):
        return s.lower().replace(" ", "_")

    prefix = norm(cls)
    candidates = glob.glob(os.path.join(data_dir, "*.pkl"))
    hits = [f for f in candidates
            if norm(os.path.basename(f)).startswith(prefix)
            and norm(os.path.basename(f)).endswith(suffix)]
    if not hits:
        raise FileNotFoundError(
            f"No {kind} embeddings for class '{cls}' in {data_dir} "
            f"(expected '{cls}_{suffix}')."
        )
    hits.sort(key=os.path.getmtime, reverse=True)
    return hits[0]


def load_class_embeddings(data_dir: str, classes):
    """Return (generated_pools, observed) dictionaries keyed by class name."""
    generated, observed = {}, {}
    for c in classes:
        with open(find_class_file(data_dir, c, "generated"), "rb") as f:
            generated[c] = np.asarray(pkl.load(f), dtype=np.float64)
        with open(find_class_file(data_dir, c, "patient"), "rb") as f:
            observed[c] = np.asarray(pkl.load(f), dtype=np.float64)
        print(f"[load] {c}: generated {generated[c].shape}, observed {observed[c].shape}")
    return generated, observed


def l2_normalize_rows(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


def entropy_bits(p) -> float:
    p = np.clip(np.asarray(p, dtype=float).ravel(), 1e-15, 1.0)
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)))


def multiclass_brier(y_true, P) -> float:
    """Mean over cases of sum_k (p_k - 1[y = k])^2."""
    P = np.asarray(P, dtype=float)
    onehot = np.eye(P.shape[1])[np.asarray(y_true, dtype=int)]
    return float(np.mean(np.sum((P - onehot) ** 2, axis=1)))


def top_label_ece(y_true, P, n_bins: int = 10) -> float:
    """Top-label ECE with equal-width bins; the first bin is closed on both ends."""
    P = np.asarray(P, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(conf)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.sum() / n * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def evaluate(y_true, P, class_names, n_bins: int = 10) -> pd.DataFrame:
    """Accuracy, macro-F1, multiclass Brier, top-label ECE, OvR AUROC, mean entropy."""
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    P = np.clip(np.asarray(P, dtype=float), 1e-15, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = P.argmax(axis=1)
    try:
        auc = float(roc_auc_score(np.eye(len(class_names))[y_true], P,
                                  multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return pd.DataFrame([{
        "n_cases": len(y_true),
        "n_classes": len(class_names),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "brier": multiclass_brier(y_true, P),
        f"ece_{n_bins}bins": top_label_ece(y_true, P, n_bins),
        "auroc_ovr_macro": auc,
        "mean_entropy_bits": float(np.mean([entropy_bits(p) for p in P])),
    }])


def make_mixture_simulator(pools, classes, samples_per_class=5, common_random=True, seed_precision=6):
    """theta -> theta-weighted mixture of per-class means of M cached embeddings."""
    classes = list(classes)
    K = len(classes)
    unit_pools = {c: pools[c] / (np.linalg.norm(pools[c], axis=1, keepdims=True) + 1e-12) for c in classes}

    def simulate(parameters):
        theta = np.clip(np.array([parameters[f"prob{i}"] for i in range(K)], dtype=float), 1e-15, None)
        theta = theta / theta.sum()
        if common_random:
            key = repr(tuple(np.round(theta, seed_precision))).encode("utf-8")
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        else:
            rng = np.random.default_rng()
        means = np.stack([
            unit_pools[c][rng.choice(len(unit_pools[c]), size=samples_per_class, replace=True)].mean(axis=0)
            for c in classes
        ])
        return {"y_hat": theta @ means}

    return simulate


# Simulated training data
def simulate_dataset(simulator, K, n_sims, alpha_prior, seed):
    rng = np.random.default_rng(seed)
    X, T = [], []
    for _ in range(int(n_sims)):
        theta = rng.dirichlet(alpha_prior)
        z = simulator({f"prob{i}": theta[i] for i in range(K)})["y_hat"]
        X.append(z / (np.linalg.norm(z) + 1e-12))
        T.append(theta)
    return np.asarray(X, dtype=np.float32), np.asarray(T, dtype=np.float32)


def _loader(X, theta, batch_size, shuffle):
    theta = np.clip(theta, 1e-8, None)
    theta = theta / (theta.sum(axis=1, keepdims=True) + 1e-8)
    return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(theta)),
                      batch_size=batch_size, shuffle=shuffle)



# Network and objective
class DirichletPosteriorNet(nn.Module):
    """MLP d -> 256 -> 256 -> 128 -> K with ReLU and dropout; softplus output."""

    def __init__(self, input_dim, n_classes, hidden_dim=256, dropout=0.20):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
        )
        self.alpha_head = nn.Linear(hidden_dim // 2, n_classes)
        self.softplus = nn.Softplus()

    def forward(self, x):
        return self.softplus(self.alpha_head(self.backbone(x))) + 1e-4


def dirichlet_nll(alpha, theta):
    theta = torch.clamp(theta, min=1e-8)
    theta = theta / torch.clamp(theta.sum(dim=1, keepdim=True), min=1e-8)
    log_prob = (torch.lgamma(alpha.sum(dim=1)) - torch.lgamma(alpha).sum(dim=1)
                + ((alpha - 1.0) * torch.log(theta)).sum(dim=1))
    return -log_prob.mean()


def train(model, train_dl, val_dl, device, epochs, lr, weight_decay):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val, best_state, log = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        model.train()
        tr = []
        for xb, tb in train_dl:
            xb, tb = xb.to(device), tb.to(device)
            opt.zero_grad()
            loss = dirichlet_nll(model(xb), tb)
            loss.backward()
            opt.step()
            tr.append(loss.item())
        model.eval()
        with torch.no_grad():
            va = [dirichlet_nll(model(xb.to(device)), tb.to(device)).item() for xb, tb in val_dl]
        tr_loss, va_loss = float(np.mean(tr)), float(np.mean(va))
        log.append({"epoch": epoch, "train_nll": tr_loss, "val_nll": va_loss})
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch:03d}  train_nll={tr_loss:.4f}  val_nll={va_loss:.4f}")
    model.load_state_dict(best_state)
    return pd.DataFrame(log)



# Closed-form Dirichlet uncertainty (bits)
def uncertainty_decomposition(alpha):
    """Total = H(E[theta]); aleatoric = E[H(theta)]; epistemic = total - aleatoric."""
    alpha = np.clip(np.asarray(alpha, dtype=np.float64), 1e-12, None)
    a0 = alpha.sum(axis=1, keepdims=True)
    mean = alpha / a0
    total = -np.sum(mean * np.log2(np.clip(mean, 1e-300, 1.0)), axis=1)
    aleatoric = -np.sum(mean * (psi(alpha + 1.0) - psi(a0 + 1.0)), axis=1) / LN2
    k = alpha.shape[1]
    diff_entropy = (np.sum(gammaln(alpha), axis=1) - gammaln(a0[:, 0])
                    + (a0[:, 0] - k) * psi(a0[:, 0])
                    - np.sum((alpha - 1.0) * psi(alpha), axis=1)) / LN2
    return total, aleatoric, total - aleatoric, diff_entropy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, help="per-class embedding cache for one simulator LLM")
    ap.add_argument("--classes", nargs="+", default=OLB_CLASSES,
                    help="class names; they are sorted, which fixes the order of theta")
    ap.add_argument("--alpha", type=float, nargs="+", default=None,
                    help="Dirichlet prior used to simulate training data (default: all ones)")
    ap.add_argument("--n_train_sims", type=int, default=20000)
    ap.add_argument("--n_val_sims", type=int, default=4000)
    ap.add_argument("--samples_per_class", type=int, default=5, help="M in the paper")
    ap.add_argument("--no_common_random", action="store_true")
    ap.add_argument("--seed_precision", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--ece_bins", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/abi")
    args = ap.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = sorted(args.classes)
    K = len(classes)
    alpha_prior = np.ones(K) if args.alpha is None else np.asarray(args.alpha, dtype=float)
    if len(alpha_prior) != K:
        raise ValueError("--alpha must have one entry per (sorted) class")

    pools, observed = load_class_embeddings(args.data_dir, classes)
    simulator = make_mixture_simulator(pools, classes, args.samples_per_class,
                                       not args.no_common_random, args.seed_precision)

    print("Simulating training data ...")
    X_tr, T_tr = simulate_dataset(simulator, K, args.n_train_sims, alpha_prior, args.seed)
    X_va, T_va = simulate_dataset(simulator, K, args.n_val_sims, alpha_prior, args.seed + 1)

    model = DirichletPosteriorNet(X_tr.shape[1], K, args.hidden_dim, args.dropout).to(device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")
    t0 = time.perf_counter()
    log = train(model, _loader(X_tr, T_tr, args.batch_size, True), _loader(X_va, T_va, args.batch_size, False),
                device, args.epochs, args.lr, args.weight_decay)
    train_sec = time.perf_counter() - t0
    log.to_csv(os.path.join(args.out_dir, "abi_training_log.csv"), index=False)
    torch.save({"state_dict": model.state_dict(), "classes": classes, "alpha_prior": alpha_prior.tolist(),
                "args": vars(args)}, os.path.join(args.out_dir, "abi_model.pt"))

    # Amortised inference on the observed cases (never seen during training).
    X_obs = np.concatenate([observed[c] for c in classes]).astype(np.float32)
    X_obs = l2_normalize_rows(X_obs).astype(np.float32)
    y_obs = np.concatenate([np.full(len(observed[c]), k) for k, c in enumerate(classes)])
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        alpha = np.concatenate([model(xb.to(device)).cpu().numpy()
                                for (xb,) in DataLoader(TensorDataset(torch.tensor(X_obs)),
                                                        batch_size=args.batch_size)])
    infer_sec = time.perf_counter() - t0

    mean = alpha / alpha.sum(axis=1, keepdims=True)
    total, aleatoric, epistemic, diff_ent = uncertainty_decomposition(alpha)
    rows = []
    for i in range(len(X_obs)):
        a0 = alpha[i].sum()
        row = {"true_class": classes[y_obs[i]], "true_idx": int(y_obs[i]),
               "pred_class": classes[int(mean[i].argmax())], "alpha0": float(a0),
               "total_entropy_bits": total[i], "aleatoric_bits": aleatoric[i],
               "epistemic_mi_bits": epistemic[i], "dirichlet_diff_entropy_bits": diff_ent[i]}
        for k, c in enumerate(classes):
            row[f"p_{c}"], row[f"alpha_{c}"] = mean[i, k], alpha[i, k]
            row[f"{c}_ci2p5"], row[f"{c}_ci97p5"] = beta.ppf([0.025, 0.975], alpha[i, k], max(a0 - alpha[i, k], 1e-12))
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out_dir, "abi_posteriors.csv"), index=False)

    metrics = evaluate(y_obs, mean, classes, n_bins=args.ece_bins)
    metrics["median_alpha0"] = float(np.median(res["alpha0"]))
    metrics["train_sec"] = train_sec
    metrics["forward_pass_sec_per_case"] = infer_sec / len(X_obs)
    metrics.to_csv(os.path.join(args.out_dir, "abi_metrics.csv"), index=False)
    print("\n" + metrics.to_string(index=False))


if __name__ == "__main__":
    main()
