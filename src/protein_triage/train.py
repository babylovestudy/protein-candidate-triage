"""Training pipeline for multi-task protein property prediction.

Supports:
- Multi-task binary classification with BCEWithLogitsLoss
- k-fold cross-validation
- Early stopping (best val loss)
- ReduceLROnPlateau scheduling
- Gradient clipping
- Class-balanced weighting
- Epoch-level metric logging
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from .config import resolve_config
from .data.curated import load_curated_dataset
from .data.datasets import PropertyDataset, build_dataloaders, make_splits
from .features.biophysical import BiophysicalExtractor
from .features.esm_embeddings import ESMEmbedder
from .models.fusion import BiophysicalMLP, MultiTaskFusionModel, SingleModalMLP
from .utils import count_parameters, get_device, load_checkpoint, save_checkpoint, set_seed


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _compute_metrics(y_true: torch.Tensor, y_prob: torch.Tensor) -> dict[str, float]:
    """Compute per-task and macro-averaged metrics."""
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
    )

    y_true_np = y_true.cpu().numpy()
    y_prob_np = y_prob.cpu().numpy()
    y_pred_np = (y_prob_np >= 0.5).astype(np.float32)

    n_tasks = y_true_np.shape[1]
    metrics: dict[str, float] = {}

    for t in range(n_tasks):
        if len(np.unique(y_true_np[:, t])) < 2:
            metrics[f"task{t}_auroc"] = 0.5
            metrics[f"task{t}_auprc"] = 0.0
            metrics[f"task{t}_f1"] = 0.0
            metrics[f"task{t}_mcc"] = 0.0
            metrics[f"task{t}_acc"] = 0.0
            continue
        metrics[f"task{t}_auroc"] = roc_auc_score(y_true_np[:, t], y_prob_np[:, t])
        metrics[f"task{t}_auprc"] = average_precision_score(y_true_np[:, t], y_prob_np[:, t])
        metrics[f"task{t}_f1"] = f1_score(y_true_np[:, t], y_pred_np[:, t], zero_division=0)
        metrics[f"task{t}_mcc"] = matthews_corrcoef(y_true_np[:, t], y_pred_np[:, t])
        metrics[f"task{t}_acc"] = accuracy_score(y_true_np[:, t], y_pred_np[:, t])

    # Macro averages
    for m in ["auroc", "auprc", "f1", "mcc", "acc"]:
        metrics[f"macro_{m}"] = float(
            np.mean([metrics[f"task{t}_{m}"] for t in range(n_tasks)])
        )
    return metrics


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    scaler: GradScaler | None = None,
    grad_clip: float | None = None,
) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        esm_emb = batch["esm_embedding"].to(device)
        phys = batch["biophysical"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        if isinstance(model, MultiTaskFusionModel):
            logits = model(esm_emb, phys)
        elif isinstance(model, BiophysicalMLP):
            logits = model(phys)
        else:
            logits = model(esm_emb)

        loss = loss_fn(logits, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_labels: list[torch.Tensor] = []
    all_probs: list[torch.Tensor] = []

    for batch in loader:
        esm_emb = batch["esm_embedding"].to(device)
        phys = batch["biophysical"].to(device)
        labels = batch["labels"].to(device)

        if isinstance(model, MultiTaskFusionModel):
            logits = model(esm_emb, phys)
        elif isinstance(model, BiophysicalMLP):
            logits = model(phys)
        else:
            logits = model(esm_emb)

        total_loss += loss_fn(logits, labels).item()
        all_labels.append(labels)
        all_probs.append(torch.sigmoid(logits))

    metrics = _compute_metrics(
        torch.cat(all_labels), torch.cat(all_probs)
    )
    metrics["val_loss"] = total_loss / len(loader)
    return metrics


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run training from config.

    Returns final validation metrics dict.
    """
    cfg = config or resolve_config(config_path)
    set_seed(cfg["data"]["seed"])
    device = get_device()

    # --- Load curated dataset ---
    dataset_path = cfg["data"].get("dataset_path", "data/processed/property_dataset.csv")
    df = load_curated_dataset(output_path=dataset_path, seed=cfg["data"]["seed"])

    task_columns = cfg["data"]["tasks"]
    sequences = df["sequence"].tolist()

    # --- Extract features ---
    print(f"Extracting ESM-2 embeddings for {len(sequences)} sequences...")
    embedder = ESMEmbedder(
        model_name=cfg["features"]["esm_model"],
        max_length=cfg["features"]["max_length"],
        pooling=cfg["features"]["pooling"],
        cache_dir=cfg["features"].get("cache_dir"),
        device=str(device),
    )
    esm_embeddings = embedder.embed(sequences)
    print(f"  ESM-2 dim: {esm_embeddings.shape[1]}")

    biophysical_features = BiophysicalExtractor.extract_batch(sequences)
    print(f"  Biophysical dim: {biophysical_features.shape[1]}")

    # --- Splits ---
    train_ds, val_ds, test_ds = make_splits(
        df, esm_embeddings, biophysical_features, task_columns,
        val_size=cfg["data"]["split"]["val"],
        test_size=cfg["data"]["split"]["test"],
        seed=cfg["data"]["seed"],
    )
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    loaders = build_dataloaders(
        train_ds, val_ds, test_ds, batch_size=cfg["training"]["batch_size"]
    )

    # --- Model ---
    arch = cfg["model"]["architecture"]
    esm_dim = esm_embeddings.shape[1]
    phys_dim = biophysical_features.shape[1]
    n_tasks = len(task_columns)

    if arch == "gnn":
        print("GNN arch requested but per-residue GNN is experimental; using MLP fusion")
        arch = "mlp"

    if arch == "mlp":
        if cfg["features"].get("use_biophysical", True):
            model = MultiTaskFusionModel(
                esm_dim=esm_dim, biophysical_dim=phys_dim, n_tasks=n_tasks,
                hidden_dims=cfg["model"]["hidden_dims"],
                dropout=cfg["model"]["dropout"],
                use_biophysical=True,
            )
            model_name = "MultiTaskFusionModel"
        else:
            model = SingleModalMLP(
                input_dim=esm_dim, n_tasks=n_tasks,
                hidden_dims=cfg["model"]["hidden_dims"],
                dropout=cfg["model"]["dropout"],
            )
            model_name = "SingleModalMLP(ESM-only)"
    elif arch == "attention":
        model = MultiTaskFusionModel(
            esm_dim=esm_dim, biophysical_dim=phys_dim, n_tasks=n_tasks,
            hidden_dims=cfg["model"]["hidden_dims"],
            dropout=cfg["model"]["dropout"],
            use_biophysical=cfg["features"].get("use_biophysical", True),
        )
        model_name = "FusionModel(attention)"
    else:
        model = SingleModalMLP(
            input_dim=esm_dim, n_tasks=n_tasks,
            hidden_dims=cfg["model"]["hidden_dims"],
            dropout=cfg["model"]["dropout"],
        )
        model_name = "SingleModalMLP"

    model = model.to(device)
    print(f"Model: {model_name} | Parameters: {count_parameters(model):,}")

    # --- Loss ---
    pos_counts = df[task_columns].sum().values
    neg_counts = len(df) - pos_counts
    if cfg["training"].get("class_weight") == "balanced":
        pos_weight = torch.tensor(
            [neg / max(pos, 1) for pos, neg in zip(pos_counts, neg_counts)],
            dtype=torch.float32,
        ).to(device)
    else:
        pos_weight = None

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # --- Optimizer & scheduler ---
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5,
        patience=cfg["training"]["lr_patience"],
    )

    scaler = GradScaler() if cfg["training"].get("use_amp") else None
    grad_clip = cfg["training"].get("grad_clip_norm")

    # --- Training loop ---
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history: list[dict] = []

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        train_loss = train_epoch(
            model, loaders["train"], optimizer, loss_fn,
            device, scaler, grad_clip,
        )
        val_metrics = validate_epoch(model, loaders["val"], loss_fn, device)
        scheduler.step(val_metrics["val_loss"])
        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        # Early stopping
        if val_metrics["val_loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["val_loss"]
            best_epoch = epoch
            patience_counter = 0
            save_checkpoint(
                model, optimizer, epoch, val_metrics,
                cfg["output"]["model_dir"] + "/best.pt",
                model_name=model_name, esm_dim=esm_dim, phys_dim=phys_dim,
                n_tasks=n_tasks, task_columns=task_columns,
            )
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d}/{cfg['training']['epochs']} | "
                f"train_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
                f"macro_auroc={val_metrics.get('macro_auroc', 0):.3f}"
            )

        if patience_counter >= cfg["training"]["early_stop_patience"]:
            print(f"Early stopping at epoch {epoch}")
            break

    # --- Final evaluation on test set ---
    print(f"\nBest epoch: {best_epoch} (val_loss={best_val_loss:.4f})")
    model_path = cfg["output"]["model_dir"] + "/best.pt"
    load_checkpoint(model_path, model, map_location=str(device))

    test_metrics = validate_epoch(model, loaders["test"], loss_fn, device)
    print("Test metrics:")
    for k, v in sorted(test_metrics.items()):
        print(f"  {k}: {v:.4f}")

    # --- Save results ---
    out_dir = Path(cfg["output"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "config": cfg,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "test_metrics": test_metrics,
        "history": history,
        "model_name": model_name,
        "n_params": count_parameters(model),
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results saved to {out_dir / 'results.json'}")

    return results


# ---------------------------------------------------------------------------
# Ablation: train baselines
# ---------------------------------------------------------------------------

def train_baselines(
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
) -> dict[str, dict]:
    """Train three model variants and compare:
    1. ESM-only MLP
    2. Biophysical-only MLP
    3. Fusion (ESM + Biophysical)
    """
    cfg = config or resolve_config(config_path)
    set_seed(cfg["data"]["seed"])
    device = get_device()

    dataset_path = cfg["data"].get("dataset_path", "data/processed/property_dataset.csv")
    df = load_curated_dataset(output_path=dataset_path, seed=cfg["data"]["seed"])
    task_columns = cfg["data"]["tasks"]
    sequences = df["sequence"].tolist()

    # Extract features once
    print(f"Extracting ESM-2 embeddings for {len(sequences)} sequences...")
    embedder = ESMEmbedder(
        model_name=cfg["features"]["esm_model"],
        max_length=cfg["features"]["max_length"],
        pooling=cfg["features"]["pooling"],
        cache_dir=cfg["features"].get("cache_dir"),
        device=str(device),
    )
    esm_embeddings = embedder.embed(sequences)
    biophysical_features = BiophysicalExtractor.extract_batch(sequences)

    train_ds, val_ds, test_ds = make_splits(
        df, esm_embeddings, biophysical_features, task_columns,
        val_size=cfg["data"]["split"]["val"],
        test_size=cfg["data"]["split"]["test"],
        seed=cfg["data"]["seed"],
    )
    loaders = build_dataloaders(
        train_ds, val_ds, test_ds, batch_size=cfg["training"]["batch_size"]
    )

    pos_counts = df[task_columns].sum().values
    neg_counts = len(df) - pos_counts
    pos_weight = torch.tensor(
        [neg / max(pos, 1) for pos, neg in zip(pos_counts, neg_counts)],
        dtype=torch.float32,
    ).to(device)

    n_tasks = len(task_columns)
    esm_dim = esm_embeddings.shape[1]
    phys_dim = biophysical_features.shape[1]

    models = {
        "ESM_only": SingleModalMLP(
            input_dim=esm_dim, n_tasks=n_tasks,
            hidden_dims=cfg["model"]["hidden_dims"],
            dropout=cfg["model"]["dropout"],
        ),
        "Biophysical_only": BiophysicalMLP(
            input_dim=phys_dim, n_tasks=n_tasks,
            dropout=cfg["model"]["dropout"],
        ),
        "Fusion": MultiTaskFusionModel(
            esm_dim=esm_dim, biophysical_dim=phys_dim, n_tasks=n_tasks,
            hidden_dims=cfg["model"]["hidden_dims"],
            dropout=cfg["model"]["dropout"],
            use_biophysical=True,
        ),
    }

    results: dict[str, dict] = {}
    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training: {name} ({count_parameters(model):,} params)")
        print(f"{'='*50}")
        model = model.to(device)

        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg["training"]["learning_rate"],
            weight_decay=cfg["training"]["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5,
            patience=cfg["training"]["lr_patience"],
        )

        best_val_loss = float("inf")
        best_epoch = 0
        patience_counter = 0

        for epoch in range(1, cfg["training"]["epochs"] + 1):
            train_loss = train_epoch(
                model, loaders["train"], optimizer, loss_fn, device,
            )
            val_metrics = validate_epoch(model, loaders["val"], loss_fn, device)
            scheduler.step(val_metrics["val_loss"])

            if val_metrics["val_loss"] < best_val_loss - 1e-4:
                best_val_loss = val_metrics["val_loss"]
                best_epoch = epoch
                patience_counter = 0
                save_checkpoint(
                    model, optimizer, epoch, val_metrics,
                    f"{cfg['output']['model_dir']}/{name}_best.pt",
                )
            else:
                patience_counter += 1

            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"  [{name}] Epoch {epoch:3d} | "
                    f"train_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
                    f"macro_auroc={val_metrics.get('macro_auroc', 0):.3f}"
                )

            if patience_counter >= cfg["training"]["early_stop_patience"]:
                break

        # Test evaluation
        load_checkpoint(
            f"{cfg['output']['model_dir']}/{name}_best.pt",
            model, map_location=str(device),
        )
        test_metrics = validate_epoch(model, loaders["test"], loss_fn, device)
        results[name] = {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "test_metrics": test_metrics,
            "n_params": count_parameters(model),
        }
        print(f"  [{name}] Test macro_auroc={test_metrics.get('macro_auroc', 0):.3f}")

    # Save comparison
    out_dir = Path(cfg["output"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "ablation_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nAblation results saved to {out_dir / 'ablation_results.json'}")

    return results


# ---------------------------------------------------------------------------
# K-fold Cross-Validation
# ---------------------------------------------------------------------------

def train_cv(
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
    n_folds: int = 5,
) -> dict[str, Any]:
    """Run k-fold cross-validation and report mean ± std metrics."""
    from sklearn.model_selection import StratifiedKFold

    cfg = config or resolve_config(config_path)
    set_seed(cfg["data"]["seed"])
    device = get_device()

    dataset_path = cfg["data"].get("dataset_path", "data/processed/property_dataset.csv")
    df = load_curated_dataset(output_path=dataset_path, seed=cfg["data"]["seed"])
    task_columns = cfg["data"]["tasks"]
    sequences = df["sequence"].tolist()
    labels_all = df[task_columns].to_numpy()

    print(f"Extracting ESM-2 embeddings for {len(sequences)} sequences...")
    embedder = ESMEmbedder(
        model_name=cfg["features"]["esm_model"], max_length=cfg["features"]["max_length"],
        pooling=cfg["features"]["pooling"], cache_dir=cfg["features"].get("cache_dir"),
        device=str(device),
    )
    esm_embeddings = embedder.embed(sequences)
    biophysical_features = BiophysicalExtractor.extract_batch(sequences)

    n_tasks = len(task_columns)
    esm_dim = esm_embeddings.shape[1]
    phys_dim = biophysical_features.shape[1]

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cfg["data"]["seed"])
    stratify_labels = labels_all[:, 0]

    fold_metrics: list[dict] = []

    for fold_idx, (train_val_idx, test_idx) in enumerate(
        skf.split(np.arange(len(df)), stratify_labels)
    ):
        print(f"\n{'='*50}\nFold {fold_idx + 1}/{n_folds}\n{'='*50}")
        from sklearn.model_selection import train_test_split
        val_frac = 0.18
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=val_frac,
            random_state=cfg["data"]["seed"] + fold_idx,
        )
        seq_ids_list = [str(df["sequence_id"].iloc[i]) for i in range(len(df))]

        train_ds = PropertyDataset(
            esm_embeddings[train_idx], biophysical_features[train_idx],
            labels_all[train_idx], [seq_ids_list[i] for i in train_idx],
        )
        val_ds = PropertyDataset(
            esm_embeddings[val_idx], biophysical_features[val_idx],
            labels_all[val_idx], [seq_ids_list[i] for i in val_idx],
        )
        test_ds = PropertyDataset(
            esm_embeddings[test_idx], biophysical_features[test_idx],
            labels_all[test_idx], [seq_ids_list[i] for i in test_idx],
        )
        loaders = build_dataloaders(
            train_ds, val_ds, test_ds, batch_size=cfg["training"]["batch_size"],
        )

        model = MultiTaskFusionModel(
            esm_dim=esm_dim, biophysical_dim=phys_dim, n_tasks=n_tasks,
            hidden_dims=cfg["model"]["hidden_dims"], dropout=cfg["model"]["dropout"],
            use_biophysical=True,
        ).to(device)

        pos_counts = df[task_columns].sum().values
        neg_counts = len(df) - pos_counts
        pos_weight = torch.tensor(
            [neg / max(pos, 1) for pos, neg in zip(pos_counts, neg_counts)],
            dtype=torch.float32,
        ).to(device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg["training"]["learning_rate"],
            weight_decay=cfg["training"]["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=cfg["training"]["lr_patience"],
        )

        best_val_loss = float("inf")
        patience_counter = 0
        for epoch in range(1, cfg["training"]["epochs"] + 1):
            train_loss = train_epoch(model, loaders["train"], optimizer, loss_fn, device)
            val_metrics = validate_epoch(model, loaders["val"], loss_fn, device)
            scheduler.step(val_metrics["val_loss"])
            if val_metrics["val_loss"] < best_val_loss - 1e-4:
                best_val_loss = val_metrics["val_loss"]
                patience_counter = 0
                save_checkpoint(
                    model, optimizer, epoch, val_metrics,
                    f"{cfg['output']['model_dir']}/cv_fold{fold_idx}_best.pt",
                )
            else:
                patience_counter += 1
            if patience_counter >= cfg["training"]["early_stop_patience"]:
                break

        load_checkpoint(
            f"{cfg['output']['model_dir']}/cv_fold{fold_idx}_best.pt",
            model, map_location=str(device),
        )
        test_metrics = validate_epoch(model, loaders["test"], loss_fn, device)
        fold_metrics.append(test_metrics)
        print(
            f"  Fold {fold_idx + 1}: macro_auroc={test_metrics.get('macro_auroc', 0):.3f}, "
            f"macro_f1={test_metrics.get('macro_f1', 0):.3f}"
        )

    # Aggregate results
    agg: dict[str, dict] = {}
    metric_names = ["macro_auroc", "macro_auprc", "macro_f1", "macro_mcc", "macro_acc"]
    for m in metric_names:
        vals = [fm.get(m, 0) for fm in fold_metrics]
        agg[m] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "folds": [float(v) for v in vals],
        }

    print(f"\n{'='*60}")
    print(f"{n_folds}-Fold CV Results (Fusion Model)")
    print(f"{'='*60}")
    print(f"{'Metric':20s} {'Mean':>8s} {'±Std':>8s}")
    print("-" * 38)
    for m in metric_names:
        print(f"{m:20s} {agg[m]['mean']:8.4f} ±{agg[m]['std']:7.4f}")

    out_dir = Path(cfg["output"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cv_results = {
        "n_folds": n_folds,
        "n_samples": len(df),
        "aggregated_metrics": agg,
        "per_fold_metrics": fold_metrics,
    }
    with open(out_dir / "cv_results.json", "w") as f:
        json.dump(cv_results, f, indent=2, default=str)
    print(f"CV results saved to {out_dir / 'cv_results.json'}")

    return cv_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train protein property prediction model")
    parser.add_argument("--config", default=None, help="YAML config path")
    parser.add_argument("--mode", choices=["train", "ablate", "cv"], default="train")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    args = parser.parse_args()

    if args.mode == "ablate":
        train_baselines(config_path=args.config)
    elif args.mode == "cv":
        train_cv(config_path=args.config, n_folds=args.folds)
    else:
        train(config_path=args.config)


if __name__ == "__main__":
    main()
