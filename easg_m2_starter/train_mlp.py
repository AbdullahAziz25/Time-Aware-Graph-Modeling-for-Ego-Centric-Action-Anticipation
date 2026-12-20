#!/usr/bin/env python3
"""Train and validate M2: an MLP using only the latest EASG graph event."""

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
from mlp import build_model, encode_event_batch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def latest_events(histories):
    # The immediately preceding event is used, even if it has no single-label target.
    return [history[-1] if history else None for history in histories]


def exclude_unk_output(logits: torch.Tensor) -> torch.Tensor:
    # Class ID 0 is reserved for unseen labels, not a learnable prediction.
    if logits.shape[1] <= 1:
        raise ValueError("The classifier must contain at least one known class plus <UNK>.")
    return logits.masked_fill(
        torch.arange(logits.shape[1], device=logits.device).unsqueeze(0) == 0,
        torch.finfo(logits.dtype).min,
    )


def masked_head_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    mask = targets > 0  # ID 0 is <UNK>; never train it as an output class.
    if not bool(mask.any()):
        # Avoid summing the masked <UNK> column (which may overflow).
        return logits[:, 1:].sum() * 0.0
    return F.cross_entropy(exclude_unk_output(logits[mask]), targets[mask])


def evaluate(model, loader, vocab, device, top_k: int = 5) -> Dict[str, Any]:
    model.eval()
    yv: List[str] = []
    yn: List[str] = []
    pv: List[str] = []
    pn: List[str] = []
    verb_known: List[bool] = []
    noun_known: List[bool] = []
    val_losses: List[float] = []

    with torch.no_grad():
        for batch in loader:
            events = latest_events(batch["histories"])
            inputs = encode_event_batch(events, vocab, device)
            v_logits, n_logits = model(*inputs)
            v_logits = exclude_unk_output(v_logits)
            n_logits = exclude_unk_output(n_logits)
            v_targets = batch["verb_targets"].to(device)
            n_targets = batch["noun_targets"].to(device)
            loss = masked_head_loss(v_logits, v_targets) + masked_head_loss(n_logits, n_targets)
            val_losses.append(float(loss.item()))

            v_top = v_logits.topk(min(top_k, v_logits.shape[1]), dim=1).indices.cpu().tolist()
            n_top = n_logits.topk(min(top_k, n_logits.shape[1]), dim=1).indices.cpu().tolist()
            v_id_to_label = {idx: label for label, idx in vocab["target_verb_to_id"].items()}
            n_id_to_label = {idx: label for label, idx in vocab["target_noun_to_id"].items()}
            v_pred_ids = v_logits.argmax(dim=1).cpu().tolist()
            n_pred_ids = n_logits.argmax(dim=1).cpu().tolist()

            for i in range(len(v_pred_ids)):
                yv.append(batch["verb_labels"][i])
                yn.append(batch["noun_labels"][i])
                pv.append(v_id_to_label.get(v_pred_ids[i], "<NO_PREDICTION>"))
                pn.append(n_id_to_label.get(n_pred_ids[i], "<NO_PREDICTION>"))
                verb_known.append(int(batch["verb_targets"][i]) > 0)
                noun_known.append(int(batch["noun_targets"][i]) > 0)

    total = len(yv)
    v_idx = [i for i, known in enumerate(verb_known) if known]
    n_idx = [i for i, known in enumerate(noun_known) if known]
    joint_idx = [i for i in range(total) if verb_known[i] and noun_known[i]]

    # Recompute top-k from label rankings in a single deterministic evaluation pass.
    # This keeps top-k metrics aligned with the covered subsets.
    v_top_hits = 0
    n_top_hits = 0
    offset = 0
    with torch.no_grad():
        for batch in loader:
            inputs = encode_event_batch(latest_events(batch["histories"]), vocab, device)
            v_logits, n_logits = model(*inputs)
            v_logits = exclude_unk_output(v_logits)
            n_logits = exclude_unk_output(n_logits)
            v_top = v_logits.topk(min(top_k, v_logits.shape[1]), dim=1).indices.cpu().tolist()
            n_top = n_logits.topk(min(top_k, n_logits.shape[1]), dim=1).indices.cpu().tolist()
            for j in range(len(v_top)):
                i = offset + j
                if verb_known[i] and int(batch["verb_targets"][j]) in v_top[j]:
                    v_top_hits += 1
                if noun_known[i] and int(batch["noun_targets"][j]) in n_top[j]:
                    n_top_hits += 1
            offset += len(v_top)

    v_correct = sum(pv[i] == yv[i] for i in v_idx)
    n_correct = sum(pn[i] == yn[i] for i in n_idx)
    joint_correct = sum(pv[i] == yv[i] and pn[i] == yn[i] for i in joint_idx)
    joint_all_correct = sum(pv[i] == yv[i] and pn[i] == yn[i] for i in range(total))

    return {
        "samples": total,
        "validation_loss": float(np.mean(val_losses)) if val_losses else 0.0,
        "verb_coverage_count": len(v_idx),
        "verb_coverage": len(v_idx) / total if total else 0.0,
        "verb_top1_accuracy_covered": v_correct / len(v_idx) if v_idx else 0.0,
        f"verb_top{top_k}_accuracy_covered": v_top_hits / len(v_idx) if v_idx else 0.0,
        "verb_macro_f1_covered": float(f1_score([yv[i] for i in v_idx], [pv[i] for i in v_idx], average="macro", zero_division=0)) if v_idx else 0.0,
        "noun_coverage_count": len(n_idx),
        "noun_coverage": len(n_idx) / total if total else 0.0,
        "noun_top1_accuracy_covered": n_correct / len(n_idx) if n_idx else 0.0,
        f"noun_top{top_k}_accuracy_covered": n_top_hits / len(n_idx) if n_idx else 0.0,
        "noun_macro_f1_covered": float(f1_score([yn[i] for i in n_idx], [pn[i] for i in n_idx], average="macro", zero_division=0)) if n_idx else 0.0,
        "joint_coverage_count": len(joint_idx),
        "joint_coverage": len(joint_idx) / total if total else 0.0,
        "joint_top1_accuracy_covered": joint_correct / len(joint_idx) if joint_idx else 0.0,
        "joint_top1_accuracy_all_targets": joint_all_correct / total if total else 0.0,
    }


def train_one_epoch(model, loader, vocab, optimizer, device, grad_clip: float = 1.0) -> float:
    model.train()
    losses = []
    for batch in loader:
        inputs = encode_event_batch(latest_events(batch["histories"]), vocab, device)
        v_targets = batch["verb_targets"].to(device)
        n_targets = batch["noun_targets"].to(device)
        v_logits, n_logits = model(*inputs)
        v_logits = exclude_unk_output(v_logits)
        n_logits = exclude_unk_output(n_logits)
        loss = masked_head_loss(v_logits, v_targets) + masked_head_loss(n_logits, n_targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", required=True)
    parser.add_argument("--output-dir", default="experiments/M2_mlp")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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

    model = build_model(
        vocab,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    print("Device:", device)
    print("========== DATASET SAMPLES ==========")
    print("Train:", train_ds.summary())
    print("Validation:", val_ds.summary())
    print("M2 input: latest event graph only; no earlier events are encoded.")

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    checkpoint_path = output_dir / "M2_mlp_best.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, vocab, optimizer, device)
        val_metrics = evaluate(model, val_loader, vocab, device, top_k=args.top_k)
        val_loss = val_metrics["validation_loss"]
        record = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(record)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"verb_top1={val_metrics['verb_top1_accuracy_covered']:.4f} | "
            f"noun_top1={val_metrics['noun_top1_accuracy_covered']:.4f} | "
            f"joint={val_metrics['joint_top1_accuracy_covered']:.4f}"
        )

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "embedding_dim": args.embedding_dim,
                        "hidden_dim": args.hidden_dim,
                        "dropout": args.dropout,
                        "seed": args.seed,
                    },
                    "best_epoch": best_epoch,
                    "best_validation_loss": best_val_loss,
                },
                checkpoint_path,
            )
            best_metrics = val_metrics
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
                break

    # Restore the best checkpoint and write its validation metrics.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    best_metrics = evaluate(model, val_loader, vocab, device, top_k=args.top_k)
    best_metrics["best_epoch"] = best_epoch
    best_metrics["best_validation_loss"] = best_val_loss

    (output_dir / "validation_metrics.json").write_text(
        json.dumps(best_metrics, indent=2), encoding="utf-8"
    )
    (output_dir / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    print("\n========== M2 BEST VALIDATION RESULTS ==========")
    for key, value in best_metrics.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    print("Saved checkpoint:", checkpoint_path)
    print("Saved metrics:", output_dir / "validation_metrics.json")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()
