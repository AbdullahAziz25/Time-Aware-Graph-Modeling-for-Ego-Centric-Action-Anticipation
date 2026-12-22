"""M5: relation-aware message-passing GNN per EASG event, followed by time-decayed recurrent memory.

Each event is a directed, typed graph derived from its triplets. Message passing
uses relation embeddings and an explicit forward/reverse direction embedding.
The graph embeddings are then processed chronologically by a GRU.

Elapsed time is represented by PNR frame differences and used to decay the recurrent state.
The implementation uses plain PyTorch (no PyG dependency).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
from torch import nn


NODE_CW = 0
NODE_VERB = 1
NODE_OBJECT = 2


def _relation_id(relation: str, relation_to_id: Dict[str, int]) -> int:
    if relation in relation_to_id:
        return int(relation_to_id[relation])
    folded = relation.casefold()
    for label, idx in relation_to_id.items():
        if str(label).casefold() == folded:
            return int(idx)
    return 0


def encode_graph_history_batch(
    histories: Sequence[List[Dict[str, Any]]],
    vocab: Dict[str, Any],
    device: torch.device,
    max_history: int = 256,
) -> Tuple[torch.Tensor, ...]:
    """Pad a batch of event-graph histories into node/edge tensors.

    Node types: 0=Camera Wearer, 1=verb/action, 2=object.
    Each triplet creates a forward edge and a reverse edge. The relation ID is
    preserved in both directions and a direction embedding distinguishes them.
    """
    if max_history < 1:
        raise ValueError("max_history must be >= 1")

    verb_to_id = vocab["graph_verb_to_id"]
    object_to_id = vocab["graph_object_to_id"]
    relation_to_id = vocab["relation_to_id"]

    # Nested event encodings, one per history timestep.
    encoded_batch: List[List[Dict[str, List[int]]]] = []
    max_t = 1
    max_nodes = 1
    max_edges = 1

    for history in histories:
        selected = list(history[-max_history:]) if history else []
        encoded_events: List[Dict[str, List[int]]] = []

        for event in selected:
            node_map: Dict[Tuple[int, str], int] = {}
            node_types: List[int] = []
            node_ids: List[int] = []
            edge_src: List[int] = []
            edge_dst: List[int] = []
            edge_rel: List[int] = []
            edge_dir: List[int] = []

            def add_node(node_type: int, label: str) -> int:
                key = (node_type, label)
                if key in node_map:
                    return node_map[key]
                node_index = len(node_types)
                node_map[key] = node_index
                node_types.append(node_type)
                if node_type == NODE_CW:
                    node_ids.append(0)
                elif node_type == NODE_VERB:
                    node_ids.append(int(verb_to_id.get(label, 0)))
                else:
                    node_ids.append(int(object_to_id.get(label, 0)))
                return node_index

            triplets = event.get("triplets", []) or []
            for triplet in triplets:
                if not isinstance(triplet, (list, tuple)) or len(triplet) != 3:
                    continue
                subject, relation, obj = (str(x).strip() for x in triplet)
                if not subject or not relation or not obj:
                    continue

                relation_folded = relation.casefold()
                if subject.casefold() == "cw":
                    src_type = NODE_CW
                    src_label = "CW"
                else:
                    # In the EASG schema, non-CW triplet subjects are action/verb nodes.
                    src_type = NODE_VERB
                    src_label = subject

                if relation_folded == "verb":
                    dst_type = NODE_VERB
                else:
                    dst_type = NODE_OBJECT
                dst_label = obj

                src_idx = add_node(src_type, src_label)
                dst_idx = add_node(dst_type, dst_label)
                rid = _relation_id(relation, relation_to_id)

                # Preserve triplet direction and allow information to flow both ways.
                edge_src.extend([src_idx, dst_idx])
                edge_dst.extend([dst_idx, src_idx])
                edge_rel.extend([rid, rid])
                edge_dir.extend([0, 1])

            delta_frames = event.get("delta_frames", 0.0)
            try:
                delta_frames = max(0.0, float(delta_frames))
            except (TypeError, ValueError):
                delta_frames = 0.0

            item = {
                "node_ids": node_ids,
                "node_types": node_types,
                "edge_src": edge_src,
                "edge_dst": edge_dst,
                "edge_rel": edge_rel,
                "edge_dir": edge_dir,
                "delta_frames": delta_frames,
            }
            encoded_events.append(item)
            max_nodes = max(max_nodes, len(node_ids))
            max_edges = max(max_edges, len(edge_src))

        encoded_batch.append(encoded_events)
        max_t = max(max_t, len(encoded_events))

    batch_size = len(histories)
    node_ids_t = torch.zeros((batch_size, max_t, max_nodes), dtype=torch.long)
    node_types_t = torch.zeros((batch_size, max_t, max_nodes), dtype=torch.long)
    node_mask_t = torch.zeros((batch_size, max_t, max_nodes), dtype=torch.bool)
    edge_src_t = torch.zeros((batch_size, max_t, max_edges), dtype=torch.long)
    edge_dst_t = torch.zeros((batch_size, max_t, max_edges), dtype=torch.long)
    edge_rel_t = torch.zeros((batch_size, max_t, max_edges), dtype=torch.long)
    edge_dir_t = torch.zeros((batch_size, max_t, max_edges), dtype=torch.long)
    edge_mask_t = torch.zeros((batch_size, max_t, max_edges), dtype=torch.bool)
    delta_frames_t = torch.zeros((batch_size, max_t), dtype=torch.float32)
    lengths = torch.zeros((batch_size,), dtype=torch.long)

    for b, events in enumerate(encoded_batch):
        # Real prediction samples have non-empty histories. Retain a single
        # empty graph slot defensively if a malformed/empty history is supplied.
        lengths[b] = max(1, len(events))
        for t, event in enumerate(events):
            delta_frames_t[b, t] = float(event["delta_frames"])
            n = len(event["node_ids"])
            e = len(event["edge_src"])
            if n:
                node_ids_t[b, t, :n] = torch.tensor(event["node_ids"], dtype=torch.long)
                node_types_t[b, t, :n] = torch.tensor(event["node_types"], dtype=torch.long)
                node_mask_t[b, t, :n] = True
            if e:
                edge_src_t[b, t, :e] = torch.tensor(event["edge_src"], dtype=torch.long)
                edge_dst_t[b, t, :e] = torch.tensor(event["edge_dst"], dtype=torch.long)
                edge_rel_t[b, t, :e] = torch.tensor(event["edge_rel"], dtype=torch.long)
                edge_dir_t[b, t, :e] = torch.tensor(event["edge_dir"], dtype=torch.long)
                edge_mask_t[b, t, :e] = True

    return tuple(
        x.to(device) for x in (
            node_ids_t, node_types_t, node_mask_t,
            edge_src_t, edge_dst_t, edge_rel_t, edge_dir_t, edge_mask_t,
            delta_frames_t, lengths,
        )
    )


class RelationalMessageLayer(nn.Module):
    """One relation-aware message-passing layer over a padded graph batch."""
    def __init__(self, hidden_dim: int, num_relations: int, dropout: float):
        super().__init__()
        self.relation_embedding = nn.Embedding(num_relations, hidden_dim)
        self.direction_embedding = nn.Embedding(2, hidden_dim)
        self.message_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.update_cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_states: torch.Tensor,    # [G, N, D]
        node_mask: torch.Tensor,      # [G, N]
        edge_src: torch.Tensor,       # [G, E]
        edge_dst: torch.Tensor,       # [G, E]
        edge_rel: torch.Tensor,       # [G, E]
        edge_dir: torch.Tensor,       # [G, E]
        edge_mask: torch.Tensor,      # [G, E]
    ) -> torch.Tensor:
        graph_count, node_count, hidden_dim = node_states.shape
        flat_states = node_states.reshape(graph_count * node_count, hidden_dim)
        flat_node_mask = node_mask.reshape(-1)

        valid = edge_mask.reshape(-1)
        if bool(valid.any()):
            offsets = (torch.arange(graph_count, device=node_states.device) * node_count).unsqueeze(1)
            src_global = (edge_src + offsets).reshape(-1)[valid]
            dst_global = (edge_dst + offsets).reshape(-1)[valid]
            rel_ids = edge_rel.reshape(-1)[valid]
            dir_ids = edge_dir.reshape(-1)[valid]

            src_states = flat_states.index_select(0, src_global)
            rel_states = self.relation_embedding(rel_ids)
            dir_states = self.direction_embedding(dir_ids)
            messages = self.message_mlp(torch.cat([src_states, rel_states, dir_states], dim=-1))

            aggregate = torch.zeros_like(flat_states)
            aggregate.index_add_(0, dst_global, messages)
            degree = torch.zeros((flat_states.shape[0], 1), device=node_states.device, dtype=node_states.dtype)
            degree.index_add_(0, dst_global, torch.ones((dst_global.numel(), 1), device=node_states.device, dtype=node_states.dtype))
            aggregate = aggregate / degree.clamp_min(1.0)
        else:
            aggregate = torch.zeros_like(flat_states)

        updated = self.update_cell(aggregate, flat_states)
        updated = self.norm(flat_states + self.dropout(updated))
        updated = updated * flat_node_mask.unsqueeze(-1).to(updated.dtype)
        return updated.reshape(graph_count, node_count, hidden_dim)


class RelationalGraphEncoder(nn.Module):
    def __init__(
        self,
        num_graph_verbs: int,
        num_graph_objects: int,
        num_relations: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_message_layers: int = 2,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.verb_embedding = nn.Embedding(num_graph_verbs, embedding_dim)
        self.object_embedding = nn.Embedding(num_graph_objects, embedding_dim)
        self.cw_embedding = nn.Parameter(torch.empty(embedding_dim))
        nn.init.normal_(self.cw_embedding, mean=0.0, std=0.02)
        self.node_type_embedding = nn.Embedding(3, embedding_dim)
        self.input_projection = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.message_layers = nn.ModuleList([
            RelationalMessageLayer(hidden_dim, num_relations, dropout)
            for _ in range(num_message_layers)
        ])
        self.graph_projection = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.empty_graph = nn.Parameter(torch.zeros(hidden_dim))

    def forward(
        self,
        node_ids: torch.Tensor,
        node_types: torch.Tensor,
        node_mask: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_dir: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Merge batch/time dimensions: every event graph is an independent graph.
        batch_size, time_steps, node_count = node_ids.shape
        graph_count = batch_size * time_steps
        ids = node_ids.reshape(graph_count, node_count)
        types = node_types.reshape(graph_count, node_count)
        mask = node_mask.reshape(graph_count, node_count)

        states = torch.zeros((*ids.shape, self.verb_embedding.embedding_dim), device=ids.device)
        cw_mask = (types == NODE_CW) & mask
        verb_mask = (types == NODE_VERB) & mask
        object_mask = (types == NODE_OBJECT) & mask
        if bool(cw_mask.any()):
            states[cw_mask] = self.cw_embedding
        if bool(verb_mask.any()):
            states[verb_mask] = self.verb_embedding(ids[verb_mask])
        if bool(object_mask.any()):
            states[object_mask] = self.object_embedding(ids[object_mask])
        states = states + self.node_type_embedding(types)
        states = self.input_projection(states)
        states = states * mask.unsqueeze(-1).to(states.dtype)

        es = edge_src.reshape(graph_count, -1)
        ed = edge_dst.reshape(graph_count, -1)
        er = edge_rel.reshape(graph_count, -1)
        edir = edge_dir.reshape(graph_count, -1)
        em = edge_mask.reshape(graph_count, -1)

        for layer in self.message_layers:
            states = layer(states, mask, es, ed, er, edir, em)

        # Mean + max readout over nodes in each event graph.
        mask_f = mask.unsqueeze(-1).to(states.dtype)
        counts = mask_f.sum(dim=1).clamp_min(1.0)
        mean_pool = (states * mask_f).sum(dim=1) / counts
        max_pool = states.masked_fill(~mask.unsqueeze(-1), torch.finfo(states.dtype).min).max(dim=1).values
        has_nodes = mask.any(dim=1)
        max_pool = torch.where(has_nodes.unsqueeze(-1), max_pool, torch.zeros_like(max_pool))

        graph_repr = self.graph_projection(torch.cat([mean_pool, max_pool], dim=-1))
        graph_repr = torch.where(
            has_nodes.unsqueeze(-1),
            graph_repr,
            self.empty_graph.unsqueeze(0).expand_as(graph_repr),
        )
        return graph_repr.reshape(batch_size, time_steps, -1)


class TimeDecayedMemory(nn.Module):
    """GRUCell memory with a learned, per-channel exponential time decay.

    delta_frames is normalized by the median positive inter-event interval in
    the training split. The decay rate is constrained positive with softplus.
    """
    def __init__(self, hidden_dim: int, initial_decay: float = 0.05):
        super().__init__()
        if initial_decay <= 0:
            raise ValueError("initial_decay must be positive")
        self.cell = nn.GRUCell(hidden_dim, hidden_dim)
        raw = torch.log(torch.expm1(torch.tensor(float(initial_decay))))
        self.raw_decay_rate = nn.Parameter(raw.repeat(hidden_dim))

    def forward(
        self,
        inputs: torch.Tensor,       # [B, T, D]
        delta_frames: torch.Tensor, # [B, T]
        lengths: torch.Tensor,      # [B]
        time_scale_frames: float,
    ) -> torch.Tensor:
        batch_size, time_steps, hidden_dim = inputs.shape
        h = inputs.new_zeros((batch_size, hidden_dim))
        decay_rate = torch.nn.functional.softplus(self.raw_decay_rate).view(1, -1)
        scale = max(float(time_scale_frames), 1.0)

        for t in range(time_steps):
            dt = delta_frames[:, t].clamp_min(0.0).unsqueeze(-1) / scale
            decay = torch.exp(-dt * decay_rate)
            decayed_h = h * decay
            proposed_h = self.cell(inputs[:, t, :], decayed_h)
            active = (t < lengths).unsqueeze(-1)
            h = torch.where(active, proposed_h, h)

        return h


class TimeAwareRelationalGNN(nn.Module):
    """M5: relational GNN event encoder followed by time-decayed memory."""
    def __init__(
        self,
        num_graph_verbs: int,
        num_graph_objects: int,
        num_relations: int,
        num_target_verbs: int,
        num_target_nouns: int,
        time_scale_frames: float,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_message_layers: int = 2,
        dropout: float = 0.40,
        initial_decay: float = 0.05,
    ):
        super().__init__()
        self.time_scale_frames = max(float(time_scale_frames), 1.0)
        self.graph_encoder = RelationalGraphEncoder(
            num_graph_verbs=num_graph_verbs,
            num_graph_objects=num_graph_objects,
            num_relations=num_relations,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_message_layers=num_message_layers,
            dropout=dropout,
        )
        self.memory = TimeDecayedMemory(hidden_dim, initial_decay=initial_decay)
        self.head_dropout = nn.Dropout(dropout)
        self.verb_head = nn.Linear(hidden_dim, num_target_verbs)
        self.noun_head = nn.Linear(hidden_dim, num_target_nouns)

    def forward(
        self,
        node_ids: torch.Tensor,
        node_types: torch.Tensor,
        node_mask: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_rel: torch.Tensor,
        edge_dir: torch.Tensor,
        edge_mask: torch.Tensor,
        delta_frames: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        graph_sequence = self.graph_encoder(
            node_ids, node_types, node_mask,
            edge_src, edge_dst, edge_rel, edge_dir, edge_mask,
        )
        memory_state = self.memory(
            graph_sequence, delta_frames, lengths, self.time_scale_frames
        )
        memory_state = self.head_dropout(memory_state)
        return self.verb_head(memory_state), self.noun_head(memory_state)


def build_model(vocab: Dict[str, Any], **kwargs: Any) -> TimeAwareRelationalGNN:
    return TimeAwareRelationalGNN(
        num_graph_verbs=len(vocab["graph_verb_to_id"]),
        num_graph_objects=len(vocab["graph_object_to_id"]),
        num_relations=len(vocab["relation_to_id"]),
        num_target_verbs=len(vocab["target_verb_to_id"]),
        num_target_nouns=len(vocab["target_noun_to_id"]),
        **kwargs,
    )
