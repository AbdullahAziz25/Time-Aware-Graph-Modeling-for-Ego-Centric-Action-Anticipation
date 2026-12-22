"""Shared EASG next-action Dataset/DataLoader utilities (same protocol as M3)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader


def load_vocabularies(processed_dir: str | Path) -> Dict[str, Any]:
    path = Path(processed_dir) / "vocabularies.json"
    with path.open("r", encoding="utf-8") as f:
        vocab = json.load(f)
    required = (
        "target_verb_to_id", "target_noun_to_id",
        "graph_verb_to_id", "graph_object_to_id", "relation_to_id",
    )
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
                raise ValueError(f"Invalid JSON in {path}, line {line_number}: {exc}") from exc
    return records


class EASGNextActionDataset(Dataset):
    """Each sample uses events strictly before one single-target event."""
    def __init__(self, jsonl_path: str | Path, vocabularies: Dict[str, Any], split_name: str):
        self.jsonl_path = Path(jsonl_path)
        self.split_name = split_name
        self.clips = read_jsonl(self.jsonl_path)
        self.verb_to_id = vocabularies["target_verb_to_id"]
        self.noun_to_id = vocabularies["target_noun_to_id"]
        self.samples: List[tuple[int, int]] = []
        self.single_target_events = 0
        self.first_event_targets_skipped = 0
        self.ambiguous_events = 0
        self.no_target_events = 0

        for clip_index, clip in enumerate(self.clips):
            for event_index, event in enumerate(clip.get("events", [])):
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
        for ci, ei in self.samples:
            target = self.clips[ci]["events"][ei]["target"]
            self.verb_oov_samples += int(target["verb"] not in self.verb_to_id)
            self.noun_oov_samples += int(target["noun"] not in self.noun_to_id)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        ci, ei = self.samples[index]
        clip = self.clips[ci]
        event = clip["events"][ei]
        target = event["target"]
        verb, noun = str(target["verb"]), str(target["noun"])
        return {
            "history": clip["events"][:ei],
            "verb_target": int(self.verb_to_id.get(verb, 0)),
            "noun_target": int(self.noun_to_id.get(noun, 0)),
            "verb_label": verb,
            "noun_label": noun,
            "clip_id": clip.get("clip_id"),
            "video_uid": clip.get("video_uid"),
            "target_event_index": ei,
            "target_pnr": event.get("pnr"),
            "target_source": event.get("target_source", "unknown"),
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
    return {
        "histories": [x["history"] for x in batch],
        "verb_targets": torch.tensor([x["verb_target"] for x in batch], dtype=torch.long),
        "noun_targets": torch.tensor([x["noun_target"] for x in batch], dtype=torch.long),
        "verb_labels": [x["verb_label"] for x in batch],
        "noun_labels": [x["noun_label"] for x in batch],
        "clip_ids": [x["clip_id"] for x in batch],
        "video_uids": [x["video_uid"] for x in batch],
        "target_event_indices": [x["target_event_index"] for x in batch],
        "target_pnrs": [x["target_pnr"] for x in batch],
        "target_sources": [x["target_source"] for x in batch],
    }


def make_dataloader(dataset: EASGNextActionDataset, batch_size: int = 16, shuffle: bool = False, num_workers: int = 0):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        collate_fn=collate_easg_batch, pin_memory=torch.cuda.is_available(),
    )
