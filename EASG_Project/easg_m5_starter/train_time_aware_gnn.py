#!/usr/bin/env python3
"""Train and validate M5: relational GNN event encoder + time-decayed memory."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from easg_data import EASGNextActionDataset, load_vocabularies, make_dataloader
from time_aware_gnn import build_model, encode_graph_history_batch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def exclude_unk_output(logits: torch.Tensor) -> torch.Tensor:
    if logits.shape[1] <= 1:
        raise ValueError("Classifier needs at least one known class plus <UNK>.")
    unknown_column = torch.arange(logits.shape[1], device=logits.device) == 0
    return logits.masked_fill(unknown_column.unsqueeze(0), torch.finfo(logits.dtype).min)


def masked_head_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    known = targets > 0
    if not bool(known.any()):
        return logits[:, 1:].sum() * 0.0
    return F.cross_entropy(exclude_unk_output(logits[known]), targets[known])


def forward_batch(model, batch, vocab, device, max_history):
    inputs = encode_graph_history_batch(batch["histories"], vocab, device, max_history=max_history)
    return model(*inputs)


def evaluate(model, loader, vocab, device, max_history: int, top_k: int = 5) -> Dict[str, Any]:
    model.eval()
    yv: List[str] = []
    yn: List[str] = []
    pv: List[str] = []
    pn: List[str] = []
    verb_known: List[bool] = []
    noun_known: List[bool] = []
    losses: List[float] = []
    v_top_hits = 0
    n_top_hits = 0
    v_id_to_label = {idx: label for label, idx in vocab["target_verb_to_id"].items()}
    n_id_to_label = {idx: label for label, idx in vocab["target_noun_to_id"].items()}

    with torch.no_grad():
        for batch in loader:
            v_logits, n_logits = forward_batch(model, batch, vocab, device, max_history)
            v_logits = exclude_unk_output(v_logits)
            n_logits = exclude_unk_output(n_logits)
            v_targets = batch["verb_targets"].to(device)
            n_targets = batch["noun_targets"].to(device)
            losses.append(float((masked_head_loss(v_logits, v_targets) + masked_head_loss(n_logits, n_targets)).item()))
            v_top = v_logits.topk(min(top_k, v_logits.shape[1]), dim=1).indices.cpu().tolist()
            n_top = n_logits.topk(min(top_k, n_logits.shape[1]), dim=1).indices.cpu().tolist()
            v_pred = v_logits.argmax(dim=1).cpu().tolist()
            n_pred = n_logits.argmax(dim=1).cpu().tolist()

            for i, (v_id, n_id) in enumerate(zip(v_pred, n_pred)):
                yv.append(batch["verb_labels"][i])
                yn.append(batch["noun_labels"][i])
                pv.append(v_id_to_label.get(v_id, "<NO_PREDICTION>"))
                pn.append(n_id_to_label.get(n_id, "<NO_PREDICTION>"))
                v_known = int(batch["verb_targets"][i]) > 0
                n_known = int(batch["noun_targets"][i]) > 0
                verb_known.append(v_known)
                noun_known.append(n_known)
                if v_known and int(batch["verb_targets"][i]) in v_top[i]:
                    v_top_hits += 1
                if n_known and int(batch["noun_targets"][i]) in n_top[i]:
                    n_top_hits += 1

    total = len(yv)
    v_idx = [i for i, keep in enumerate(verb_known) if keep]
    n_idx = [i for i, keep in enumerate(noun_known) if keep]
    joint_idx = [i for i in range(total) if verb_known[i] and noun_known[i]]

    return {
        "samples": total,
        "validation_loss": float(np.mean(losses)) if losses else 0.0,
        "verb_coverage_count": len(v_idx),
        "verb_coverage": len(v_idx) / total if total else 0.0,
        "verb_top1_accuracy_covered": sum(pv[i] == yv[i] for i in v_idx) / len(v_idx) if v_idx else 0.0,
        f"verb_top{top_k}_accuracy_covered": v_top_hits / len(v_idx) if v_idx else 0.0,
        "verb_macro_f1_covered": float(f1_score([yv[i] for i in v_idx], [pv[i] for i in v_idx], average="macro", zero_division=0)) if v_idx else 0.0,
        "noun_coverage_count": len(n_idx),
        "noun_coverage": len(n_idx) / total if total else 0.0,
        "noun_top1_accuracy_covered": sum(pn[i] == yn[i] for i in n_idx) / len(n_idx) if n_idx else 0.0,
        f"noun_top{top_k}_accuracy_covered": n_top_hits / len(n_idx) if n_idx else 0.0,
        "noun_macro_f1_covered": float(f1_score([yn[i] for i in n_idx], [pn[i] for i in n_idx], average="macro", zero_division=0)) if n_idx else 0.0,
        "joint_coverage_count": len(joint_idx),
        "joint_coverage": len(joint_idx) / total if total else 0.0,
        "joint_top1_accuracy_covered": sum(pv[i] == yv[i] and pn[i] == yn[i] for i in joint_idx) / len(joint_idx) if joint_idx else 0.0,
        "joint_top1_accuracy_all_targets": sum(pv[i] == yv[i] and pn[i] == yn[i] for i in range(total)) / total if total else 0.0,
    }


def train_one_epoch(model, loader, vocab, optimizer, device, max_history: int, grad_clip: float = 1.0) -> float:
    model.train()
    losses = []
    for batch in loader:
        v_targets = batch["verb_targets"].to(device)
        n_targets = batch["noun_targets"].to(device)
        v_logits, n_logits = forward_batch(model, batch, vocab, device, max_history)
        loss = masked_head_loss(v_logits, v_targets) + masked_head_loss(n_logits, n_targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0


def estimate_training_time_scale(dataset) -> float:
    """Median positive delta_frames from training clips only."""
    gaps = []
    for clip in dataset.clips:
        for event in clip.get("events", []):
            try:
                gap = float(event.get("delta_frames", 0.0))
            except (TypeError, ValueError):
                continue
            if gap > 0:
                gaps.append(gap)
    if not gaps:
        return 1.0
    return float(np.median(gaps))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", required=True)
    parser.add_argument("--output-dir", default="experiments/M5_time_aware_gnn")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.40)
    parser.add_argument("--initial-decay", type=float, default=0.05)
    parser.add_argument("--max-history", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.gnn_layers < 1:
        raise SystemExit("--gnn-layers must be >= 1")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processed_dir = Path(args.processed_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab = load_vocabularies(processed_dir)
    train_ds = EASGNextActionDataset(processed_dir / "sequences_train.jsonl", vocab, "train")
    val_ds = EASGNextActionDataset(processed_dir / "sequences_val.jsonl", vocab, "val")
    train_loader = make_dataloader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = make_dataloader(val_ds, batch_size=args.batch_size, shuffle=False)
    time_scale_frames = estimate_training_time_scale(train_ds)

    model = build_model(
        vocab,
        time_scale_frames=time_scale_frames,
        initial_decay=args.initial_decay,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_message_layers=args.gnn_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    print("Device:", device)
    print("========== DATASET SAMPLES ==========")
    print("Train:", train_ds.summary())
    print("Validation:", val_ds.summary())
    print("M5 input: chronological history of complete event triplet graphs.")
    print("M5 graph encoder: relation-aware message passing with directed/reverse edge indicators.")
    print("M5 temporal encoder: per-channel exponential decay followed by a GRUCell update.")
    print(f"Training-only median positive time interval: {time_scale_frames:.3f} frames")
    print(f"Initial decay rate: {args.initial_decay:.4f} per median interval")
    print("Maximum history length:", args.max_history)
    print("GNN message-passing layers:", args.gnn_layers)

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    history = []
    checkpoint_path = output_dir / "M5_time_aware_gnn_best.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, vocab, optimizer, device, args.max_history)
        metrics = evaluate(model, val_loader, vocab, device, args.max_history, top_k=args.top_k)
        val_loss = metrics["validation_loss"]
        history.append({"epoch": epoch, "train_loss": train_loss, **metrics})
        print(
            f"Epoch {epoch:03d}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | verb_top1={metrics['verb_top1_accuracy_covered']:.4f} | "
            f"noun_top1={metrics['noun_top1_accuracy_covered']:.4f} | "
            f"joint={metrics['joint_top1_accuracy_covered']:.4f}"
        )

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "state_dict": model.state_dict(),
                "config": {
                    "embedding_dim": args.embedding_dim,
                    "hidden_dim": args.hidden_dim,
                    "num_message_layers": args.gnn_layers,
                    "dropout": args.dropout,
                    "initial_decay": args.initial_decay,
                    "time_scale_frames": time_scale_frames,
                    "max_history": args.max_history,
                    "seed": args.seed,
                },
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
            }, checkpoint_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
                break

    if not checkpoint_path.exists():
        raise RuntimeError("Training ended without saving a checkpoint.")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    best_metrics = evaluate(model, val_loader, vocab, device, args.max_history, top_k=args.top_k)
    best_metrics["best_epoch"] = best_epoch
    best_metrics["best_validation_loss"] = best_val_loss
    best_metrics["max_history"] = args.max_history
    best_metrics["gnn_layers"] = args.gnn_layers
    best_metrics["time_scale_frames"] = time_scale_frames
    best_metrics["initial_decay"] = args.initial_decay

    (output_dir / "validation_metrics.json").write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print("\n========== M5 BEST VALIDATION RESULTS ==========")
    for key, value in best_metrics.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    print("Saved checkpoint:", checkpoint_path)
    print("Saved metrics:", output_dir / "validation_metrics.json")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()
