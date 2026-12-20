"""M2: MLP classifier over the most recent EASG event graph.

The event graph is represented as a set of typed triplets. Each triplet is
encoded from subject, relation, and object embeddings, then pooled (mean + max)
into a fixed-size graph vector. No earlier event history is passed to M2.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch import nn


def encode_event_batch(
    events: Sequence[Dict[str, Any] | None],
    vocab: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, ...]:
    """Convert a list of event dictionaries into padded typed-triplet tensors."""
    verb_to_id = vocab["graph_verb_to_id"]
    object_to_id = vocab["graph_object_to_id"]
    relation_to_id = vocab["relation_to_id"]

    per_event: List[List[Tuple[int, int, int, int, int]]] = []
    max_triplets = 1

    for event in events:
        rows: List[Tuple[int, int, int, int, int]] = []
        if event is not None:
            for triplet in event.get("triplets", []) or []:
                if not isinstance(triplet, (list, tuple)) or len(triplet) != 3:
                    continue
                subject, relation, obj = (str(x).strip() for x in triplet)
                if not subject or not relation or not obj:
                    continue

                relation_key = relation.casefold()
                is_cw_subject = int(subject.casefold() == "cw")
                if is_cw_subject:
                    subject_id = 0  # actor embedding is used instead
                else:
                    subject_id = int(verb_to_id.get(subject, 0))

                # The object of the special CW --verb--> action edge is a verb node.
                object_is_verb = int(relation_key == "verb")
                if object_is_verb:
                    object_id = int(verb_to_id.get(obj, 0))
                else:
                    object_id = int(object_to_id.get(obj, 0))

                relation_id = int(relation_to_id.get(relation, relation_to_id.get(relation_key, 0)))
                rows.append((subject_id, relation_id, object_id, is_cw_subject, object_is_verb))

        per_event.append(rows)
        max_triplets = max(max_triplets, len(rows))

    batch_size = len(events)
    subject_ids = torch.zeros((batch_size, max_triplets), dtype=torch.long)
    relation_ids = torch.zeros((batch_size, max_triplets), dtype=torch.long)
    object_ids = torch.zeros((batch_size, max_triplets), dtype=torch.long)
    subject_is_cw = torch.zeros((batch_size, max_triplets), dtype=torch.bool)
    object_is_verb = torch.zeros((batch_size, max_triplets), dtype=torch.bool)
    mask = torch.zeros((batch_size, max_triplets), dtype=torch.bool)

    for i, rows in enumerate(per_event):
        for j, (sid, rid, oid, cw_flag, verb_flag) in enumerate(rows):
            subject_ids[i, j] = sid
            relation_ids[i, j] = rid
            object_ids[i, j] = oid
            subject_is_cw[i, j] = bool(cw_flag)
            object_is_verb[i, j] = bool(verb_flag)
            mask[i, j] = True

    return tuple(
        tensor.to(device)
        for tensor in (
            subject_ids,
            relation_ids,
            object_ids,
            subject_is_cw,
            object_is_verb,
            mask,
        )
    )


class LastGraphMLP(nn.Module):
    """MLP that predicts the next verb and noun from the latest graph only."""

    def __init__(
        self,
        num_graph_verbs: int,
        num_graph_objects: int,
        num_relations: int,
        num_target_verbs: int,
        num_target_nouns: int,
        embedding_dim: int = 64,
        hidden_dim: int = 256,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.verb_embedding = nn.Embedding(num_graph_verbs, embedding_dim)
        self.object_embedding = nn.Embedding(num_graph_objects, embedding_dim)
        self.relation_embedding = nn.Embedding(num_relations, embedding_dim)
        self.actor_embedding = nn.Parameter(torch.empty(1, embedding_dim))
        nn.init.normal_(self.actor_embedding, mean=0.0, std=0.02)

        self.triplet_encoder = nn.Sequential(
            nn.Linear(3 * embedding_dim, 2 * embedding_dim),
            nn.GELU(),
            nn.LayerNorm(2 * embedding_dim),
        )

        pooled_dim = 4 * embedding_dim  # mean pool + max pool over 2*D triplets
        self.shared = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.verb_head = nn.Linear(hidden_dim, num_target_verbs)
        self.noun_head = nn.Linear(hidden_dim, num_target_nouns)

    def forward(
        self,
        subject_ids: torch.Tensor,
        relation_ids: torch.Tensor,
        object_ids: torch.Tensor,
        subject_is_cw: torch.Tensor,
        object_is_verb: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        subj = self.verb_embedding(subject_ids)
        actor = self.actor_embedding.view(1, 1, -1).expand_as(subj)
        subj = torch.where(subject_is_cw.unsqueeze(-1), actor, subj)

        # IDs are drawn from different vocabularies depending on object type.
        # Clamp the unused branch for each triplet so both embeddings can be
        # evaluated safely before torch.where selects the correct one.
        object_ids_for_object_table = object_ids.clamp(
            max=self.object_embedding.num_embeddings - 1
        )
        object_ids_for_verb_table = object_ids.clamp(
            max=self.verb_embedding.num_embeddings - 1
        )
        obj_as_object = self.object_embedding(object_ids_for_object_table)
        obj_as_verb = self.verb_embedding(object_ids_for_verb_table)
        obj = torch.where(object_is_verb.unsqueeze(-1), obj_as_verb, obj_as_object)
        rel = self.relation_embedding(relation_ids)

        triplet_repr = self.triplet_encoder(torch.cat([subj, rel, obj], dim=-1))
        mask_f = mask.unsqueeze(-1).to(triplet_repr.dtype)
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        mean_pool = (triplet_repr * mask_f).sum(dim=1) / denom

        # Exclude padding entries from max pooling. Empty graphs map to zeros.
        max_pool = triplet_repr.masked_fill(~mask.unsqueeze(-1), torch.finfo(triplet_repr.dtype).min).max(dim=1).values
        empty = ~mask.any(dim=1)
        max_pool = torch.where(empty.unsqueeze(-1), torch.zeros_like(max_pool), max_pool)

        graph_repr = torch.cat([mean_pool, max_pool], dim=-1)
        hidden = self.shared(graph_repr)
        return self.verb_head(hidden), self.noun_head(hidden)


def build_model(vocab: Dict[str, Any], **kwargs: Any) -> LastGraphMLP:
    """Construct M2 using the supplied training-only vocabularies."""
    return LastGraphMLP(
        num_graph_verbs=len(vocab["graph_verb_to_id"]),
        num_graph_objects=len(vocab["graph_object_to_id"]),
        num_relations=len(vocab["relation_to_id"]),
        num_target_verbs=len(vocab["target_verb_to_id"]),
        num_target_nouns=len(vocab["target_noun_to_id"]),
        **kwargs,
    )
