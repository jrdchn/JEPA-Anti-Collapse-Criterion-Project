"""Evaluate frozen embeddings with a linear probe, kNN, or both."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import pdist
from sklearn.neighbors import KNeighborsRegressor


def evaluate_linear_probe(x_train, y_train, x_val, y_val):
    """Return MSE history for embeddings and paired (alpha, zeta) labels."""
    x_train, y_train, x_val, y_val = (
        torch.as_tensor(values, dtype=torch.float32).detach().cpu()
        for values in (x_train, y_train, x_val, y_val)
    )
    for features, labels in ((x_train, y_train), (x_val, y_val)):
        if features.ndim != 2 or not all(features.shape):
            raise ValueError("Each split needs a nonempty 2D embeddings array.")
        if labels.shape != (features.shape[0], 2):
            raise ValueError("Each embedding needs one label row ordered (alpha, zeta).")
        if not torch.isfinite(features).all() or not torch.isfinite(labels).all():
            raise ValueError("Embeddings and labels must be finite.")
    if x_train.shape[1] != x_val.shape[1]:
        raise ValueError("Training and validation embeddings must have the same width.")

    y_mean = y_train.mean(dim=0)
    y_std = y_train.std(dim=0, correction=0)
    if (y_std == 0).any():
        raise ValueError("Both parameters must vary in the training split to z-score them.")
    y_train = (y_train - y_mean) / y_std
    y_val = (y_val - y_mean) / y_std

    x_mean = x_train.mean(dim=0)
    x_std = x_train.std(dim=0, correction=0)
    # Keep constant or nearly constant features from being divided by tiny numbers.
    x_scale = torch.where(x_std > 1e-8, x_std, 1.0)
    x_train = (x_train - x_mean) / x_scale
    x_val = (x_val - x_mean) / x_scale

    torch.manual_seed(42)
    probe = nn.Linear(x_train.shape[1], 2)
    loss = nn.MSELoss()
    optimizer = torch.optim.SGD(probe.parameters(), lr=0.01)
    num_epochs = 1000
    history = []

    for epoch in range(1, num_epochs + 1):
        optimizer.zero_grad()
        loss(probe(x_train), y_train).backward()
        optimizer.step()

        if epoch == 1 or epoch % 50 == 0 or epoch == num_epochs:
            with torch.no_grad():
                train_mse = loss(probe(x_train), y_train).item()
                errors = (probe(x_val) - y_val).square()
                alpha_mse, zeta_mse = errors.mean(dim=0).tolist()
                history.append({
                    "epoch": epoch,
                    "train_mse": train_mse,
                    "val_mse": errors.mean().item(),
                    "val_alpha_mse": alpha_mse,
                    "val_zeta_mse": zeta_mse,
                })

    return history

def evaluate_linear_probe_exact(x_train, y_train, x_val, y_val, rcond=1e-6):
    """Return MSE of the same single linear layer, solved exactly instead of by 1000 steps.

    Features and labels are z-scored exactly as in evaluate_linear_probe. The layer's weights
    and bias are then the least-squares solution on the training split. Directions whose
    singular value is below rcond times the largest are treated as zero (minimum-norm
    solution); the embeddings are stored in float32, so smaller directions are rounding noise.
    """
    x_train, y_train, x_val, y_val = (
        np.asarray(values, dtype=np.float64) for values in (x_train, y_train, x_val, y_val)
    )
    y_mean = y_train.mean(axis=0)
    y_std = y_train.std(axis=0)
    if (y_std == 0).any():
        raise ValueError("Both parameters must vary in the training split to z-score them.")
    y_train = (y_train - y_mean) / y_std
    y_val = (y_val - y_mean) / y_std

    x_mean = x_train.mean(axis=0)
    x_std = x_train.std(axis=0)
    x_scale = np.where(x_std > 1e-8, x_std, 1.0)
    x_train = (x_train - x_mean) / x_scale
    x_val = (x_val - x_mean) / x_scale

    def with_bias(features):
        return np.concatenate([features, np.ones((len(features), 1))], axis=1)

    weights, _, rank, _ = np.linalg.lstsq(with_bias(x_train), y_train, rcond=rcond)
    train_mse = float(np.mean((with_bias(x_train) @ weights - y_train) ** 2))
    errors = (with_bias(x_val) @ weights - y_val) ** 2
    alpha_mse, zeta_mse = errors.mean(axis=0).tolist()
    return {
        "train_mse": train_mse,
        "val_mse": float(errors.mean()),
        "val_alpha_mse": alpha_mse,
        "val_zeta_mse": zeta_mse,
        "rank": int(rank),
    }


def load_split(path, features=None):
    with np.load(path, allow_pickle=False) as split:
        embeddings = split["embeddings"]
        labels = split["labels"]
    if embeddings.ndim == 2:
        if features is not None:
            raise ValueError(f"{path} already contains vectors. Omit --features to use them as saved.")
    elif embeddings.ndim >= 3:
        if features == "pooled":
            embeddings = embeddings.mean(axis=tuple(range(2, embeddings.ndim)))
        else:
            embeddings = embeddings.reshape(len(embeddings), -1)
    else:
        raise ValueError(f"{path} must contain one feature vector or grid per clip.")
    return embeddings, labels


def evaluate_knn_regression(x_train, y_train, x_val, y_val):
    """Return overall and per-parameter validation MSE for kNN."""
    x_train, y_train, x_val, y_val = (
        torch.as_tensor(values, dtype=torch.float32).detach().cpu()
        for values in (x_train, y_train, x_val, y_val)
    )
    y_mean = y_train.mean(dim=0)
    y_std = y_train.std(dim=0, correction=0)
    if (y_std == 0).any():
        raise ValueError("Both parameters must vary in the training split to z-score them.")
    y_train = (y_train - y_mean) / y_std
    y_val = (y_val - y_mean) / y_std

    x_mean = x_train.mean(dim=0)
    x_std = x_train.std(dim=0, correction=0)

    # Keep constant or nearly constant features from being divided by tiny numbers.
    x_scale = torch.where(x_std > 1e-8, x_std, 1.0)
    x_train = (x_train - x_mean) / x_scale
    x_val = (x_val - x_mean) / x_scale

    knn = KNeighborsRegressor(n_neighbors= 5, metric= 'euclidean', weights='uniform')

    knn.fit(x_train, y_train)
    predictions = knn.predict(x_val)
    squared_errors = (predictions - y_val.numpy()) ** 2
    alpha_mse, zeta_mse = squared_errors.mean(axis=0).tolist()
    return {
        "val_mse": squared_errors.mean().item(),
        "val_alpha_mse": alpha_mse,
        "val_zeta_mse": zeta_mse,
    }


def embedding_diagnostics(embeddings):
    """Measure variation among validation clips before feature standardization."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or len(embeddings) < 2 or embeddings.shape[1] == 0:
        raise ValueError("Diagnostics need at least two clips with nonempty feature vectors.")
    if not np.isfinite(embeddings).all():
        raise ValueError("Diagnostics require finite embeddings.")

    centered = embeddings - embeddings.mean(axis=0)
    median_std = float(np.median(np.sqrt(np.einsum("ij,ij->j", centered, centered) / len(centered))))
    if centered.shape[1] > len(centered):
        # For wide grids, recover singular values and distances from the smaller clip Gram matrix.
        gram = centered @ centered.T
        eigenvalues = np.linalg.eigvalsh(gram)
        tolerance = np.finfo(gram.dtype).eps * len(gram) * eigenvalues[-1]
        singular_values = np.sqrt(eigenvalues[eigenvalues > tolerance])
        rows, cols = np.triu_indices(len(gram), k=1)
        diagonal = gram.diagonal()
        squared_distances = diagonal[rows] + diagonal[cols] - 2 * gram[rows, cols]
        median_distance = float(np.median(np.sqrt(np.clip(squared_distances, 0, None))))
    else:
        singular_values = np.linalg.svd(centered, compute_uv=False)
        singular_values = singular_values[singular_values > 0]
        median_distance = float(np.median(pdist(centered)))

    effective_rank = 0.0
    if len(singular_values):
        proportions = singular_values / singular_values.sum()
        effective_rank = float(np.exp(-np.sum(proportions * np.log(proportions))))

    return {
        "validation_clips": len(centered),
        "features_per_clip": centered.shape[1],
        "median_feature_std": median_std,
        "centered_effective_rank": effective_rank,
        "median_euclidean_distance": median_distance,
        "median_distance_per_sqrt_feature_count": median_distance / np.sqrt(centered.shape[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, help="Training embeddings and labels (.npz)")
    parser.add_argument("--val", type=Path, help="Validation embeddings and labels (.npz)")
    parser.add_argument("--features", choices=("flattened", "pooled"),
                        help="Readout for full grids (default: flattened)")
    parser.add_argument("--probe", choices=("linear", "knn", "both"), default="linear")
    parser.add_argument("--exact-linear", action="store_true",
                        help="With --probe both: also report the linear layer solved exactly (least squares)")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Include spread, effective rank, and pairwise distance before feature scaling")
    parser.add_argument("--output", type=Path, help="Save metrics as JSON")
    args = parser.parse_args()

    if (args.train is None) != (args.val is None):
        parser.error("--train and --val must be provided together")
    if args.exact_linear and args.probe != "both":
        parser.error("--exact-linear needs --probe both")

    if args.train is None:
        print("Running with synthetic embeddings and labels.")
        generator = torch.Generator().manual_seed(42)
        x = torch.randn(250, 8, generator=generator)
        y = torch.stack([2 * x[:, 0], x[:, 1] - x[:, 2]], dim=1)
        x_train, y_train, x_val, y_val = x[:200], y[:200], x[200:], y[200:]
    else:
        x_train, y_train = load_split(args.train, args.features)
        x_val, y_val = load_split(args.val, args.features)

    inputs = (x_train, y_train, x_val, y_val)
    if args.probe == "linear":
        # Preserve the existing JSON history format for linear-only runs.
        report = evaluate_linear_probe(*inputs)
        summary = report[-1]
    elif args.probe == "knn":
        report = summary = evaluate_knn_regression(*inputs)
    else:
        history = evaluate_linear_probe(*inputs)
        knn = evaluate_knn_regression(*inputs)
        report = {"linear_probe": history, "knn": knn}
        summary = {"linear_probe": history[-1], "knn": knn}
        if args.exact_linear:
            report["linear_probe_exact"] = summary["linear_probe_exact"] = evaluate_linear_probe_exact(*inputs)
    if args.diagnostics:
        diagnostics = embedding_diagnostics(x_val)
        if args.probe == "both":
            report["diagnostics"] = diagnostics
            summary["diagnostics"] = diagnostics
        else:
            probe_key = "linear_probe" if args.probe == "linear" else "knn"
            report = {probe_key: report, "diagnostics": diagnostics}
            summary = {probe_key: summary, "diagnostics": diagnostics}
    print(json.dumps(summary, indent=2, allow_nan=False))
    if args.output is not None:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
