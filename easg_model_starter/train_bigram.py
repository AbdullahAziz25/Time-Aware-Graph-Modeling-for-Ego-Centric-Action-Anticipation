#!/usr/bin/env python3
"""Train and validate M1 (count-based bigram) on processed EASG data.

The test partition is deliberately not evaluated here. Keep it untouched until
model selection and all experimental decisions are complete.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from sklearn.metrics import f1_score

from easg_data import (
    EASGNextActionDataset,
    load_vocabularies,
    make_dataloader,
)
from bigram import BigramBaseline


def safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def evaluate(model: BigramBaseline, loader, top_k: int = 5) -> Dict[str, Any]:
    yv_all: List[str] = []
    yn_all: List[str] = []
    pv_all: List[str] = []
    pn_all: List[str] = []
    verb_topk_hits = 0
    noun_topk_hits = 0
    verb_covered = 0
    noun_covered = 0
    joint_covered = 0
    joint_correct_covered = 0
    joint_correct_all = 0
    num_samples = 0

    for batch in loader:
        for history, true_verb, true_noun, verb_id, noun_id in zip(
            batch["histories"],
            batch["verb_labels"],
            batch["noun_labels"],
            batch["verb_targets"].tolist(),
            batch["noun_targets"].tolist(),
        ):
            verb_ranking, noun_ranking = model.predict_rankings(history, top_k=top_k)
            pred_verb = verb_ranking[0] if verb_ranking else "<NO_PREDICTION>"
            pred_noun = noun_ranking[0] if noun_ranking else "<NO_PREDICTION>"

            num_samples += 1
            yv_all.append(true_verb)
            yn_all.append(true_noun)
            pv_all.append(pred_verb)
            pn_all.append(pred_noun)

            # Unknown evaluation labels are not learnable in this closed-set
            # classifier. Evaluate each head on its covered subset and report
            # coverage explicitly.
            verb_is_known = int(verb_id) > 0
            noun_is_known = int(noun_id) > 0

            if verb_is_known:
                verb_covered += 1
                verb_topk_hits += int(true_verb in verb_ranking)

            if noun_is_known:
                noun_covered += 1
                noun_topk_hits += int(true_noun in noun_ranking)

            if verb_is_known and noun_is_known:
                joint_covered += 1
                joint_correct_covered += int(
                    pred_verb == true_verb and pred_noun == true_noun
                )

            # Strict all-sample accuracy counts OOV targets as incorrect.
            joint_correct_all += int(
                pred_verb == true_verb and pred_noun == true_noun
            )

    # Macro-F1 is calculated on each head's covered subset only.
    # Reconstruct coverage masks from the dataset's encoded target IDs.
    # ID 0 is reserved for labels absent from the training vocabulary.
    verb_mask = []
    noun_mask = []
    for batch in loader:
        verb_mask.extend(int(x) > 0 for x in batch["verb_targets"].tolist())
        noun_mask.extend(int(x) > 0 for x in batch["noun_targets"].tolist())
    yv_cov = [y for y, keep in zip(yv_all, verb_mask) if keep]
    pv_cov = [p for p, keep in zip(pv_all, verb_mask) if keep]
    yn_cov = [y for y, keep in zip(yn_all, noun_mask) if keep]
    pn_cov = [p for p, keep in zip(pn_all, noun_mask) if keep]

    return {
        "samples": num_samples,
        "verb_coverage_count": verb_covered,
        "verb_coverage": safe_ratio(verb_covered, num_samples),
        "verb_top1_accuracy_covered": safe_ratio(
            sum(p == y for p, y in zip(pv_cov, yv_cov)), verb_covered
        ),
        f"verb_top{top_k}_accuracy_covered": safe_ratio(verb_topk_hits, verb_covered),
        "verb_macro_f1_covered": (
            float(f1_score(yv_cov, pv_cov, average="macro", zero_division=0))
            if yv_cov else 0.0
        ),
        "noun_coverage_count": noun_covered,
        "noun_coverage": safe_ratio(noun_covered, num_samples),
        "noun_top1_accuracy_covered": safe_ratio(
            sum(p == y for p, y in zip(pn_cov, yn_cov)), noun_covered
        ),
        f"noun_top{top_k}_accuracy_covered": safe_ratio(noun_topk_hits, noun_covered),
        "noun_macro_f1_covered": (
            float(f1_score(yn_cov, pn_cov, average="macro", zero_division=0))
            if yn_cov else 0.0
        ),
        "joint_coverage_count": joint_covered,
        "joint_coverage": safe_ratio(joint_covered, num_samples),
        "joint_top1_accuracy_covered": safe_ratio(
            joint_correct_covered, joint_covered
        ),
        "joint_top1_accuracy_all_targets": safe_ratio(
            joint_correct_all, num_samples
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", required=True)
    parser.add_argument("--output-dir", default="experiments/M1_bigram")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab = load_vocabularies(processed_dir)
    train_ds = EASGNextActionDataset(
        processed_dir / "sequences_train.jsonl", vocab, "train"
    )
    val_ds = EASGNextActionDataset(
        processed_dir / "sequences_val.jsonl", vocab, "val"
    )

    train_loader = make_dataloader(
        train_ds, batch_size=args.batch_size, shuffle=False
    )
    val_loader = make_dataloader(
        val_ds, batch_size=args.batch_size, shuffle=False
    )

    print("========== DATASET SAMPLES ==========")
    print("Train:", train_ds.summary())
    print("Validation:", val_ds.summary())

    model = BigramBaseline().fit(train_loader)
    metrics = evaluate(model, val_loader, top_k=args.top_k)

    model_path = output_dir / "M1_bigram_counts.json"
    metrics_path = output_dir / "validation_metrics.json"
    model.save(model_path)
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print("\n========== M1 VALIDATION RESULTS ==========")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nSaved model:", model_path)
    print("Saved metrics:", metrics_path)
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()
