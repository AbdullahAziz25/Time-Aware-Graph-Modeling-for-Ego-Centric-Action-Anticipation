"""M3: Flat-sequence GRU over symbolic verb-noun action history.

No graph relations or video features are used. Each previous event is encoded
from its action_pairs. Ambiguous/missing-target events remain in the history:
- multiple action_pairs at one PNR are mean-pooled into one timestep;
- if there are no complete pairs, input_verbs/input_nouns provide partial
  symbolic context;
- completely empty events receive a learned empty-event representation.

The GRU processes events in chronological order. Elapsed time and relation
labels are deliberately not supplied to M3 (those are studied by M4/M5).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch import nn


def _as_strings(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    return [str(x).strip() for x in values if str(x).strip()]


def encode_history_batch(
    histories: Sequence[List[Dict[str, Any]]],
    vocab: Dict[str, Any],
    device: torch.device,
    max_history: int = 256,
) -> Tuple[torch.Tensor, ...]:
    """Build padded IDs/masks for each event in each history.

    Tensors have shape [B, T, K], with K>=1. Padding is identified by masks,
    not by the value of ID 0 (which is the training-vocabulary <UNK> token).
    The most recent ``max_history`` events are retained if a sequence is longer.
    """
    if max_history < 1:
        raise ValueError("max_history must be at least 1")

    verb_to_id = vocab["graph_verb_to_id"]
    noun_to_id = vocab["graph_object_to_id"]

    encoded: List[List[Dict[str, List[Tuple[int, int]]]]] = []
    max_t = 1
    max_pairs = 1
    max_fallback_verbs = 1
    max_fallback_nouns = 1

    for history in histories:
        selected = list(history[-max_history:]) if history else []
        # A prediction sample should always have history, but retain a safe
        # one-step empty sequence representation for defensive use.
        rows: List[Dict[str, List[Tuple[int, int]]]] = []
        for event in selected:
            pairs: List[Tuple[int, int]] = []
            raw_pairs = event.get("action_pairs", []) or []
            for pair in raw_pairs:
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    verb, noun = str(pair[0]).strip(), str(pair[1]).strip()
                    if verb and noun:
                        pairs.append((int(verb_to_id.get(verb, 0)), int(noun_to_id.get(noun, 0))))

            fallback_verbs = [int(verb_to_id.get(v, 0)) for v in _as_strings(event.get("input_verbs"))]
            fallback_nouns = [int(noun_to_id.get(n, 0)) for n in _as_strings(event.get("input_nouns"))]
            rows.append({
                "pairs": pairs,
                "fallback_verbs": fallback_verbs,
                "fallback_nouns": fallback_nouns,
            })
            max_pairs = max(max_pairs, len(pairs))
            max_fallback_verbs = max(max_fallback_verbs, len(fallback_verbs))
            max_fallback_nouns = max(max_fallback_nouns, len(fallback_nouns))

        encoded.append(rows)
        max_t = max(max_t, len(rows))

    batch_size = len(histories)
    pair_v = torch.zeros((batch_size, max_t, max_pairs), dtype=torch.long)
    pair_n = torch.zeros((batch_size, max_t, max_pairs), dtype=torch.long)
    pair_mask = torch.zeros((batch_size, max_t, max_pairs), dtype=torch.bool)

    fallback_v = torch.zeros((batch_size, max_t, max_fallback_verbs), dtype=torch.long)
    fallback_v_mask = torch.zeros((batch_size, max_t, max_fallback_verbs), dtype=torch.bool)
    fallback_n = torch.zeros((batch_size, max_t, max_fallback_nouns), dtype=torch.long)
    fallback_n_mask = torch.zeros((batch_size, max_t, max_fallback_nouns), dtype=torch.bool)

    lengths = torch.zeros((batch_size,), dtype=torch.long)

    for b, rows in enumerate(encoded):
        lengths[b] = max(1, len(rows))
        for t, row in enumerate(rows):
            for k, (v_id, n_id) in enumerate(row["pairs"]):
                pair_v[b, t, k] = v_id
                pair_n[b, t, k] = n_id
                pair_mask[b, t, k] = True
            for k, v_id in enumerate(row["fallback_verbs"]):
                fallback_v[b, t, k] = v_id
                fallback_v_mask[b, t, k] = True
            for k, n_id in enumerate(row["fallback_nouns"]):
                fallback_n[b, t, k] = n_id
                fallback_n_mask[b, t, k] = True

    return tuple(
        tensor.to(device)
        for tensor in (
            pair_v,
            pair_n,
            pair_mask,
            fallback_v,
            fallback_v_mask,
            fallback_n,
            fallback_n_mask,
            lengths,
        )
    )


class FlatActionGRU(nn.Module):
    """GRU over event-level pooled verb-noun embeddings."""

    def __init__(
        self,
        num_graph_verbs: int,
        num_graph_objects: int,
        num_target_verbs: int,
        num_target_nouns: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.40,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        self.verb_embedding = nn.Embedding(num_graph_verbs, embedding_dim)
        self.noun_embedding = nn.Embedding(num_graph_objects, embedding_dim)

        # Pair representation is [verb_embedding || noun_embedding]. Partial
        # events use mean-pooled available labels and explicit presence flags.
        self.event_projection = nn.Sequential(
            nn.Linear(2 * embedding_dim + 3, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.empty_event = nn.Parameter(torch.zeros(hidden_dim))

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head_dropout = nn.Dropout(dropout)
        self.verb_head = nn.Linear(hidden_dim, num_target_verbs)
        self.noun_head = nn.Linear(hidden_dim, num_target_nouns)

    @staticmethod
    def _masked_mean(emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).to(emb.dtype)
        return (emb * mask_f).sum(dim=-2) / mask_f.sum(dim=-2).clamp_min(1.0)

    def forward(
        self,
        pair_v_ids: torch.Tensor,
        pair_n_ids: torch.Tensor,
        pair_mask: torch.Tensor,
        fallback_v_ids: torch.Tensor,
        fallback_v_mask: torch.Tensor,
        fallback_n_ids: torch.Tensor,
        fallback_n_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # [B,T,K,D]
        pair_v_emb = self.verb_embedding(pair_v_ids)
        pair_n_emb = self.noun_embedding(pair_n_ids)
        pair_emb = torch.cat([pair_v_emb, pair_n_emb], dim=-1)
        pooled_pairs = self._masked_mean(pair_emb, pair_mask)

        fallback_v_emb = self.verb_embedding(fallback_v_ids)
        fallback_n_emb = self.noun_embedding(fallback_n_ids)
        pooled_fallback_v = self._masked_mean(fallback_v_emb, fallback_v_mask)
        pooled_fallback_n = self._masked_mean(fallback_n_emb, fallback_n_mask)

        has_pairs = pair_mask.any(dim=-1)
        has_fallback_v = fallback_v_mask.any(dim=-1)
        has_fallback_n = fallback_n_mask.any(dim=-1)

        # Prefer paired verb-noun representations. Use partial labels only for
        # events for which no complete pair could be extracted.
        fallback_repr = torch.cat([pooled_fallback_v, pooled_fallback_n], dim=-1)
        action_repr = torch.where(has_pairs.unsqueeze(-1), pooled_pairs, fallback_repr)

        flags = torch.stack(
            [has_pairs, has_fallback_v, has_fallback_n], dim=-1
        ).to(action_repr.dtype)
        event_repr = self.event_projection(torch.cat([action_repr, flags], dim=-1))

        is_empty = ~(has_pairs | has_fallback_v | has_fallback_n)
        event_repr = torch.where(
            is_empty.unsqueeze(-1),
            self.empty_event.view(1, 1, -1).expand_as(event_repr),
            event_repr,
        )

        # Ignore padded timesteps in the GRU. Histories are chronological.
        packed = nn.utils.rnn.pack_padded_sequence(
            event_repr,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        final_state = self.head_dropout(hidden[-1])
        return self.verb_head(final_state), self.noun_head(final_state)


def build_model(vocab: Dict[str, Any], **kwargs: Any) -> FlatActionGRU:
    return FlatActionGRU(
        num_graph_verbs=len(vocab["graph_verb_to_id"]),
        num_graph_objects=len(vocab["graph_object_to_id"]),
        num_target_verbs=len(vocab["target_verb_to_id"]),
        num_target_nouns=len(vocab["target_noun_to_id"]),
        **kwargs,
    )
