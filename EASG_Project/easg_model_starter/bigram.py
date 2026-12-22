"""Count-based M1 bigram baseline for EASG next-action anticipation."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from easg_data import latest_valid_action


class BigramBaseline:
    """Predict next verb and noun from the most recent valid action pair.

    Primary conditionals:
        P(next verb | previous verb, previous noun)
        P(next noun | previous verb, previous noun)

    Backoff:
        verb: previous verb -> global next-verb frequency
        noun: previous noun -> global next-noun frequency

    If no valid previous action exists in the history, global frequencies are
    used. Ties are broken lexicographically for deterministic results.
    """

    def __init__(self) -> None:
        self.verb_by_pair: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        self.noun_by_pair: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        self.verb_by_previous_verb: Dict[str, Counter] = defaultdict(Counter)
        self.noun_by_previous_noun: Dict[str, Counter] = defaultdict(Counter)
        self.global_verbs: Counter = Counter()
        self.global_nouns: Counter = Counter()
        self.num_transitions = 0

    def fit(self, train_loader) -> "BigramBaseline":
        for batch in train_loader:
            histories = batch["histories"]
            next_verbs = batch["verb_labels"]
            next_nouns = batch["noun_labels"]

            for history, next_verb, next_noun in zip(
                histories, next_verbs, next_nouns
            ):
                previous = latest_valid_action(history)

                self.global_verbs[next_verb] += 1
                self.global_nouns[next_noun] += 1
                self.num_transitions += 1

                if previous is None:
                    continue

                previous_verb, previous_noun = previous
                pair = (previous_verb, previous_noun)

                self.verb_by_pair[pair][next_verb] += 1
                self.noun_by_pair[pair][next_noun] += 1
                self.verb_by_previous_verb[previous_verb][next_verb] += 1
                self.noun_by_previous_noun[previous_noun][next_noun] += 1

        if self.num_transitions == 0:
            raise ValueError("No training transitions were found for M1.")
        return self

    @staticmethod
    def _rank(counter: Counter) -> List[str]:
        return [label for label, _ in sorted(counter.items(), key=lambda x: (-x[1], x[0]))]

    def predict_rankings(
        self, history: List[Dict[str, Any]], top_k: int = 5
    ) -> Tuple[List[str], List[str]]:
        previous = latest_valid_action(history)

        if previous is None:
            verb_counter = self.global_verbs
            noun_counter = self.global_nouns
        else:
            previous_verb, previous_noun = previous
            pair = (previous_verb, previous_noun)

            verb_counter = self.verb_by_pair.get(pair)
            if not verb_counter:
                verb_counter = self.verb_by_previous_verb.get(previous_verb)
            if not verb_counter:
                verb_counter = self.global_verbs

            noun_counter = self.noun_by_pair.get(pair)
            if not noun_counter:
                noun_counter = self.noun_by_previous_noun.get(previous_noun)
            if not noun_counter:
                noun_counter = self.global_nouns

        return self._rank(verb_counter)[:top_k], self._rank(noun_counter)[:top_k]

    def save(self, path: str | Path) -> None:
        def serialize(table):
            return [
                {
                    "condition": list(key) if isinstance(key, tuple) else key,
                    "counts": dict(counter),
                }
                for key, counter in table.items()
            ]

        payload = {
            "model": "M1_bigram",
            "num_training_transitions": self.num_transitions,
            "verb_by_pair": serialize(self.verb_by_pair),
            "noun_by_pair": serialize(self.noun_by_pair),
            "verb_by_previous_verb": serialize(self.verb_by_previous_verb),
            "noun_by_previous_noun": serialize(self.noun_by_previous_noun),
            "global_verbs": dict(self.global_verbs),
            "global_nouns": dict(self.global_nouns),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
