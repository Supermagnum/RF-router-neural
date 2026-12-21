#!/usr/bin/env python3
"""Train and score a CPU MLP on the v22 final direct-dB targets.

PyTorch is not installed. sklearn MLPRegressor has no dropout, no AdamW, and
no mask for missing targets, so this module implements the requested network
with NumPy: standardized inputs, hidden layers 128-128-64, ReLU, dropout 0.1,
AdamW, and early stopping on an inner validation split. Missing 1296 MHz
labels are masked out of the loss.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from gate_v22_final import (  # noqa: E402
    LGBM_KW,
    N_BOOT,
    SEEDS,
    TARGETS,
    bootstrap_mae,
    fit_predict,
    load_rows,
    score,
    shuffled_group_folds,
)
from v22_features import FIXED_FEATURE_KEYS, ideal_s11_table  # noqa: E402

OUT = ROOT / "out" / "mlp_v22"
MODEL_DIR = ROOT / "models" / "v22_mlp"
HIDDEN = (128, 128, 64)
DROPOUT = 0.1
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH = 256
MAX_EPOCHS = 250
PATIENCE = 25
VAL_FRACTION = 0.15


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def target_matrix(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = np.asarray([r["X_fix"] for r in rows], dtype=np.float64)
    Y = np.zeros((len(rows), len(TARGETS)), dtype=np.float64)
    M = np.zeros((len(rows), len(TARGETS)), dtype=np.float64)
    groups = np.asarray([r["group"] for r in rows])
    for i, row in enumerate(rows):
        for j, target in enumerate(TARGETS):
            band = target.split("_", 1)[1]
            if band in row["present"]:
                Y[i, j] = row["y"][target]
                M[i, j] = 1.0
    return X, Y, M, groups


class Standardizer:
    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def to_dict(self) -> dict:
        return {"mean": self.mean_.tolist(), "scale": self.scale_.tolist()}


class NumpyMLP:
    def __init__(self, n_in: int, n_out: int, seed: int, hidden=HIDDEN, dropout=DROPOUT):
        rng = np.random.default_rng(seed)
        dims = [n_in, *hidden, n_out]
        self.W = []
        self.b = []
        for a, c in zip(dims[:-1], dims[1:]):
            self.W.append(rng.normal(0.0, np.sqrt(2.0 / a), size=(a, c)))
            self.b.append(np.zeros(c))
        self.dropout = dropout
        self.rng = rng
        self.n_layers = len(self.W)

    def copy_params(self):
        return [w.copy() for w in self.W], [b.copy() for b in self.b]

    def load_params(self, params) -> None:
        W, b = params
        self.W = [w.copy() for w in W]
        self.b = [b.copy() for b in b]

    def forward(self, X: np.ndarray, train: bool) -> tuple[np.ndarray, list]:
        cache = []
        h = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            if i < self.n_layers - 1:
                a = np.maximum(z, 0.0)
                mask = None
                if train and self.dropout > 0.0:
                    mask = (self.rng.random(a.shape) >= self.dropout).astype(np.float64)
                    a = a * mask / (1.0 - self.dropout)
                cache.append((h, z, mask))
                h = a
            else:
                cache.append((h, z, None))
                h = z
        return h, cache

    def predict(self, X: np.ndarray) -> np.ndarray:
        y, _ = self.forward(X, train=False)
        return y

    def loss_and_grads(self, X, Y, M, train: bool):
        pred, cache = self.forward(X, train=train)
        diff = (pred - Y) * M
        denom = max(float(M.sum()), 1.0)
        loss = float(np.sum(diff * diff) / denom)
        if not train:
            return loss, None, None
        g = (2.0 / denom) * diff
        gW = [None] * self.n_layers
        gb = [None] * self.n_layers
        for i in range(self.n_layers - 1, -1, -1):
            h, z, mask = cache[i]
            gW[i] = h.T @ g
            gb[i] = g.sum(axis=0)
            if i == 0:
                break
            g = g @ self.W[i].T
            _h_prev, z_prev, mask_prev = cache[i - 1]
            g = g * (z_prev > 0.0)
            if mask_prev is not None:
                g = g * mask_prev / (1.0 - self.dropout)
        return loss, gW, gb


def adamw_init(model: NumpyMLP):
    state = []
    for W, b in zip(model.W, model.b):
        state.append(
            {
                "mW": np.zeros_like(W),
                "vW": np.zeros_like(W),
                "mb": np.zeros_like(b),
                "vb": np.zeros_like(b),
            }
        )
    return state


def adamw_step(model: NumpyMLP, state, gW, gb, step: int, lr=LR, wd=WEIGHT_DECAY) -> None:
    b1, b2, eps = 0.9, 0.999, 1e-8
    for i in range(model.n_layers):
        st = state[i]
        st["mW"] = b1 * st["mW"] + (1 - b1) * gW[i]
        st["vW"] = b2 * st["vW"] + (1 - b2) * (gW[i] * gW[i])
        st["mb"] = b1 * st["mb"] + (1 - b1) * gb[i]
        st["vb"] = b2 * st["vb"] + (1 - b2) * (gb[i] * gb[i])
        mW = st["mW"] / (1 - b1**step)
        vW = st["vW"] / (1 - b2**step)
        mb = st["mb"] / (1 - b1**step)
        vb = st["vb"] / (1 - b2**step)
        model.W[i] -= lr * (mW / (np.sqrt(vW) + eps) + wd * model.W[i])
        model.b[i] -= lr * (mb / (np.sqrt(vb) + eps))


def fit_mlp(X, Y, M, seed: int, n_out: int) -> tuple[NumpyMLP, dict]:
    rng = np.random.default_rng(seed)
    n = len(X)
    n_val = max(1, int(round(VAL_FRACTION * n)))
    order = rng.permutation(n)
    val_idx = order[:n_val]
    tr_idx = order[n_val:]
    model = NumpyMLP(X.shape[1], n_out, seed=seed)
    state = adamw_init(model)
    best = None
    best_val = np.inf
    wait = 0
    step = 0
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(MAX_EPOCHS):
        rng.shuffle(tr_idx)
        for start in range(0, len(tr_idx), BATCH):
            batch = tr_idx[start : start + BATCH]
            _loss, gW, gb = model.loss_and_grads(X[batch], Y[batch], M[batch], train=True)
            step += 1
            adamw_step(model, state, gW, gb, step)
        tr_loss, _, _ = model.loss_and_grads(X[tr_idx], Y[tr_idx], M[tr_idx], train=False)
        val_loss, _, _ = model.loss_and_grads(X[val_idx], Y[val_idx], M[val_idx], train=False)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        if val_loss + 1e-6 < best_val:
            best_val = val_loss
            best = model.copy_params()
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best is not None:
        model.load_params(best)
    history["best_val_loss"] = float(best_val)
    history["epochs"] = len(history["train_loss"])
    return model, history


def scale_targets(Y, M, fit_idx) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.zeros(Y.shape[1])
    scale = np.ones(Y.shape[1])
    for j in range(Y.shape[1]):
        obs = Y[fit_idx, j][M[fit_idx, j] > 0]
        if len(obs):
            mean[j] = float(obs.mean())
            std = float(obs.std())
            scale[j] = std if std > 1e-8 else 1.0
    Ys = (Y - mean) / scale
    Ys[M == 0] = 0.0
    return Ys, mean, scale


def oof_mlp(X, Y, M, groups, seed: int) -> np.ndarray:
    pred = np.zeros_like(Y)
    n_splits = min(5, len(set(groups.tolist())))
    for tr, te in shuffled_group_folds(groups, n_splits, seed):
        scaler = Standardizer().fit(X[tr])
        Ys, mean, scale = scale_targets(Y, M, tr)
        model, _hist = fit_mlp(scaler.transform(X[tr]), Ys[tr], M[tr], seed, Y.shape[1])
        raw = model.predict(scaler.transform(X[te]))
        pred[te] = raw * scale + mean
    return pred


def oof_mlp_per_target(X, Y, M, groups, seed: int) -> np.ndarray:
    pred = np.zeros_like(Y)
    for j in range(Y.shape[1]):
        idx = np.where(M[:, j] > 0)[0]
        n_splits = min(5, len(set(groups[idx].tolist())))
        for tr_rel, te_rel in shuffled_group_folds(groups[idx], n_splits, seed):
            tr = idx[tr_rel]
            te = idx[te_rel]
            scaler = Standardizer().fit(X[tr])
            Ys, mean, scale = scale_targets(Y[:, [j]], M[:, [j]], tr)
            model, _hist = fit_mlp(scaler.transform(X[tr]), Ys[tr], M[tr][:, [j]], seed + j, 1)
            raw = model.predict(scaler.transform(X[te])).reshape(-1)
            pred[te, j] = raw * scale[0] + mean[0]
    return pred


def oof_lgbm(X, Y, M, groups, seed: int) -> np.ndarray:
    pred = np.zeros_like(Y)
    for j in range(Y.shape[1]):
        idx = np.where(M[:, j] > 0)[0]
        n_splits = min(5, len(set(groups[idx].tolist())))
        col = np.zeros(len(idx))
        for tr_rel, te_rel in shuffled_group_folds(groups[idx], n_splits, seed):
            col[te_rel] = fit_predict(X[idx[tr_rel]], Y[idx[tr_rel], j], X[idx[te_rel]], seed)
        pred[idx, j] = col
    return pred


def summarize(Y, M, groups, seed_preds: list[np.ndarray]) -> dict:
    out = {}
    stacked = np.stack(seed_preds, axis=0)
    pred_mean = stacked.mean(axis=0)
    for j, target in enumerate(TARGETS):
        idx = np.where(M[:, j] > 0)[0]
        seed_maes = []
        gate = None
        n = None
        label_std = None
        for pred in seed_preds:
            sc = score(Y[idx, j], pred[idx, j])
            seed_maes.append(sc["mae"])
            gate = sc["gate"]
            n = sc["n"]
            label_std = sc["std"]
        boot = bootstrap_mae(Y[idx, j], pred_mean[idx, j], groups[idx], n_boot=N_BOOT, seed=7)
        mae_mean = float(np.mean(seed_maes))
        out[target] = {
            "n": n,
            "mae_mean": mae_mean,
            "mae_seeds": seed_maes,
            "gate": gate,
            "label_std": label_std,
            "bootstrap_std": boot["spread_std"],
            "mae_plus_boot_std": mae_mean + boot["spread_std"],
            "pass_point": bool(mae_mean <= gate),
        }
    return out


def save_model(model: NumpyMLP, scaler: Standardizer, y_mean, y_scale, path: Path) -> None:
    payload = {
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "y_mean": np.asarray(y_mean),
        "y_scale": np.asarray(y_scale),
    }
    for i, (W, b) in enumerate(zip(model.W, model.b)):
        payload[f"W{i}"] = W
        payload[f"b{i}"] = b
    np.savez(path, **payload)


def plot_learning_curve(history: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="train loss")
    ax.plot(epochs, history["val_loss"], label="validation loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("masked MSE")
    ax.set_title("MLP learning curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_network(model: NumpyMLP, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    layers = [model.W[0].shape[0]] + [w.shape[1] for w in model.W]
    fig, ax = plt.subplots(figsize=(12, 7), facecolor="#070b14")
    ax.set_facecolor("#070b14")
    xs = np.linspace(0.08, 0.92, len(layers))
    coords = []
    for x, n in zip(xs, layers):
        shown = n if n <= 32 else 32
        ys = np.linspace(0.08, 0.92, shown)
        coords.append(np.column_stack([np.full(shown, x), ys]))
        ax.scatter(
            np.full(shown, x),
            ys,
            s=18,
            c="#d7f6ff",
            alpha=0.95,
            linewidths=0,
            zorder=3,
        )
    rng = np.random.default_rng(0)
    for i, W in enumerate(model.W):
        src = coords[i]
        dst = coords[i + 1]
        src_idx = np.linspace(0, W.shape[0] - 1, len(src)).astype(int)
        dst_idx = np.linspace(0, W.shape[1] - 1, len(dst)).astype(int)
        sub = np.abs(W[np.ix_(src_idx, dst_idx)])
        scale = float(sub.max()) if sub.size and sub.max() > 0 else 1.0
        segs = []
        colors = []
        for a in range(len(src)):
            for b in range(len(dst)):
                mag = float(sub[a, b]) / scale
                if mag < 0.08 and rng.random() > 0.15:
                    continue
                segs.append([src[a], dst[b]])
                colors.append((0.25 + 0.75 * mag, 0.55 + 0.35 * mag, 1.0, 0.08 + 0.55 * mag))
        if segs:
            ax.add_collection(LineCollection(segs, colors=colors, linewidths=0.6, zorder=2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("v22 MLP", color="#e8f7ff", pad=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def recommend(lgbm: dict, mlp: dict, ens: dict) -> dict:
    rec = {}
    for target in TARGETS:
        cands = {
            "LightGBM": lgbm[target]["mae_mean"],
            "MLP": mlp[target]["mae_mean"],
            "ensemble": ens[target]["mae_mean"],
        }
        best = min(cands, key=cands.get)
        rec[target] = best
    return rec


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("=== load ===", flush=True)
    ideal = ideal_s11_table()
    rows, cascade_fail, artefact = load_rows(ideal)
    X, Y, M, groups = target_matrix(rows)
    print(f"rows={len(rows)} features={X.shape[1]} artefact={artefact}", flush=True)

    lgbm_preds = []
    mlp_preds = []
    per_preds = []
    for seed in SEEDS:
        print(f"=== seed {seed} LightGBM ===", flush=True)
        lgbm_preds.append(oof_lgbm(X, Y, M, groups, seed))
        print(f"=== seed {seed} MLP multi-output ===", flush=True)
        mlp_preds.append(oof_mlp(X, Y, M, groups, seed))
        print(f"=== seed {seed} MLP per-target ===", flush=True)
        per_preds.append(oof_mlp_per_target(X, Y, M, groups, seed))

    ens_preds = [0.5 * (a + b) for a, b in zip(lgbm_preds, mlp_preds)]
    lgbm = summarize(Y, M, groups, lgbm_preds)
    mlp = summarize(Y, M, groups, mlp_preds)
    per = summarize(Y, M, groups, per_preds)
    ens = summarize(Y, M, groups, ens_preds)
    rec = recommend(lgbm, mlp, ens)

    print("=== final MLP on all data ===", flush=True)
    scaler = Standardizer().fit(X)
    Ys, y_mean, y_scale = scale_targets(Y, M, np.arange(len(X)))
    final_model, history = fit_mlp(scaler.transform(X), Ys, M, seed=22, n_out=len(TARGETS))
    save_model(final_model, scaler, y_mean, y_scale, MODEL_DIR / "mlp_multi.npz")
    plot_learning_curve(history, OUT / "mlp_learning_curve.png")
    plot_network(final_model, OUT / "mlp_network.png")

    result = {
        "created": utc(),
        "n_rows": len(rows),
        "cascade_fail": len(cascade_fail),
        "feature_keys": FIXED_FEATURE_KEYS,
        "ideal_s11": ideal,
        "s11_gt_1_counts": artefact,
        "architecture": {
            "hidden": list(HIDDEN),
            "activation": "relu",
            "dropout": DROPOUT,
            "optimizer": "AdamW",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "early_stopping": True,
            "outputs": TARGETS,
            "missing_1296_mask": True,
            "backend": "numpy",
            "note": "PyTorch is not installed. sklearn MLPRegressor cannot apply dropout, AdamW, or a missing-target mask.",
        },
        "lightgbm": lgbm,
        "mlp_multi": mlp,
        "mlp_per_target": per,
        "ensemble_lgbm_mlp_multi": ens,
        "recommend": rec,
        "final_history": {
            "epochs": history["epochs"],
            "best_val_loss": history["best_val_loss"],
        },
    }
    (OUT / "compare.json").write_text(json.dumps(result, indent=2))
    for target in TARGETS:
        print(
            f"{target} lgbm={lgbm[target]['mae_mean']:.4f} mlp={mlp[target]['mae_mean']:.4f} "
            f"ens={ens[target]['mae_mean']:.4f} gate={lgbm[target]['gate']:.4f} rec={rec[target]}",
            flush=True,
        )
    print("wrote compare.json", flush=True)


if __name__ == "__main__":
    main()
