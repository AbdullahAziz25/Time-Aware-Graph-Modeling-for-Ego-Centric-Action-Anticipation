"""PyTorch Dataset/DataLoader utilities for the processed EASG sequences.

Prediction protocol:
  - Input: all event timesteps strictly before target event j.
  - Target: event j, provided it has one unambiguous verb-noun target.
  - Events with no target or ambiguous simultaneous targets remain in the
    history for later predictions.
  - The first event of each clip is not a prediction target because no
    annotated history is available before it.

This makes the prediction examples consistent across M1-M5.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset


def load_vocabularies(processed_dir: str | Path) -> Dict[str, Any]:
    path = Path(processed_dir) / "vocabularies.json"
    with path.open("r", encoding="utf-8") as f:
        vocab = json.load(f)

    required = ("target_verb_to_id", "target_noun_to_id")
    missing = [key for key in required if key not in vocab]
    if missing:
        raise ValueError(f"Vocabulary file is missing keys: {missing}")
    return vocab


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc
    return records


class EASGNextActionDataset(Dataset):
    """Creates next-action samples from event sequences stored as JSONL.

    A sample at target index j contains events[:j] as its history and event[j]
    as its target. Targets with an unseen validation/test label are retained;
    their encoded ID is 0 (<UNK>) and evaluation code should mask them for
    closed-set metrics while reporting coverage separately.
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        vocabularies: Dict[str, Any],
        split_name: str,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.split_name = split_name
        self.clips = read_jsonl(self.jsonl_path)

        self.verb_to_id = vocabularies["target_verb_to_id"]
        self.noun_to_id = vocabularies["target_noun_to_id"]

        # Store references to each clip and target position; don't duplicate
        # the (potentially long) prefix for every sample in memory.
        self.samples: List[tuple[int, int]] = []
        self.single_target_events = 0
        self.first_event_targets_skipped = 0
        self.ambiguous_events = 0
        self.no_target_events = 0

        for clip_index, clip in enumerate(self.clips):
            events = clip.get("events", [])
            for event_index, event in enumerate(events):
                status = event.get("target_status")
                target = event.get("target")

                if status == "ambiguous_multi_action_same_pnr":
                    self.ambiguous_events += 1
                    continue

                if status != "single_target" or not isinstance(target, dict):
                    self.no_target_events += 1
                    continue

                self.single_target_events += 1

                if event_index == 0:
                    self.first_event_targets_skipped += 1
                    continue

                self.samples.append((clip_index, event_index))

        self.verb_oov_samples = 0
        self.noun_oov_samples = 0
        for clip_index, event_index in self.samples:
            target = self.clips[clip_index]["events"][event_index]["target"]
            if target["verb"] not in self.verb_to_id:
                self.verb_oov_samples += 1
            if target["noun"] not in self.noun_to_id:
                self.noun_oov_samples += 1

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        clip_index, target_index = self.samples[index]
        clip = self.clips[clip_index]
        events = clip["events"]
        target_event = events[target_index]
        target = target_event["target"]

        verb = str(target["verb"])
        noun = str(target["noun"])

        return {
            "history": events[:target_index],
            "verb_target": int(self.verb_to_id.get(verb, 0)),
            "noun_target": int(self.noun_to_id.get(noun, 0)),
            "verb_label": verb,
            "noun_label": noun,
            "clip_id": clip.get("clip_id"),
            "video_uid": clip.get("video_uid"),
            "target_event_index": target_index,
            "target_pnr": target_event.get("pnr"),
            "target_source": target_event.get("target_source", "unknown"),
        }

    def summary(self) -> Dict[str, int]:
        return {
            "clips": len(self.clips),
            "single_target_events": self.single_target_events,
            "prediction_samples": len(self.samples),
            "first_event_targets_skipped": self.first_event_targets_skipped,
            "ambiguous_events": self.ambiguous_events,
            "events_without_target": self.no_target_events,
            "verb_oov_samples": self.verb_oov_samples,
            "noun_oov_samples": self.noun_oov_samples,
        }


def collate_easg_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-length histories without padding graph structures yet."""
    return {
        "histories": [item["history"] for item in batch],
        "verb_targets": torch.tensor(
            [item["verb_target"] for item in batch], dtype=torch.long
        ),
        "noun_targets": torch.tensor(
            [item["noun_target"] for item in batch], dtype=torch.long
        ),
        "verb_labels": [item["verb_label"] for item in batch],
        "noun_labels": [item["noun_label"] for item in batch],
        "clip_ids": [item["clip_id"] for item in batch],
        "video_uids": [item["video_uid"] for item in batch],
        "target_event_indices": [item["target_event_index"] for item in batch],
        "target_pnrs": [item["target_pnr"] for item in batch],
        "target_sources": [item["target_source"] for item in batch],
    }


def make_dataloader(
    dataset: EASGNextActionDataset,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
):
    """Small wrapper to keep DataLoader settings consistent across models."""
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_easg_batch,
        pin_memory=torch.cuda.is_available(),
    )


def latest_valid_action(history: List[Dict[str, Any]]) -> Optional[tuple[str, str]]:
    """Return the most recent unambiguous verb-noun pair in the history."""
    for event in reversed(history):
        target = event.get("target")
        if event.get("target_status") == "single_target" and isinstance(target, dict):
            verb = target.get("verb")
            noun = target.get("noun")
            if verb is not None and noun is not None:
                return str(verb), str(noun)
    return None
