"""Stage 4 (core): Builds the discourse graph node/edge representation
consumed by the GraphSAGE GNN."""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from src.feedback.argument_tagger import COMPONENT_TYPES

EMBED_DIM = 384
ARG_TAG_DIM = len(COMPONENT_TYPES)  # 5
EXTRA_DIM = 2  # position_ratio + length_ratio
FEATURE_DIM = EMBED_DIM + ARG_TAG_DIM + EXTRA_DIM  # 391


@dataclass
class GraphResult:
    X: np.ndarray
    A: np.ndarray
    edges_dict: Dict[int, List[Tuple[int, str, float]]]
    arg_tags: List[str]
    feature_dim: int = field(default=FEATURE_DIM)


class DiscourseGraphBuilder:
    def _one_hot(self, label: str) -> np.ndarray:
        vec = np.zeros(ARG_TAG_DIM)
        if label in COMPONENT_TYPES:
            vec[COMPONENT_TYPES.index(label)] = 1.0
        return vec

    def build(self, sentences: List[str], embeddings: np.ndarray,
              edges: List[Tuple[int, int, str, float]], arg_tags: List[str]) -> GraphResult:
        n = len(sentences)
        if n == 0:
            return GraphResult(X=np.zeros((0, FEATURE_DIM)), A=np.zeros((0, 0)),
                                edges_dict={}, arg_tags=[])

        embeddings = np.asarray(embeddings)
        if embeddings.shape[1] != EMBED_DIM:
            if embeddings.shape[1] < EMBED_DIM:
                pad = np.zeros((n, EMBED_DIM - embeddings.shape[1]))
                embeddings = np.concatenate([embeddings, pad], axis=1)
            else:
                embeddings = embeddings[:, :EMBED_DIM]

        lengths = np.array([len(s.split()) for s in sentences], dtype=float)
        max_len = lengths.max() if lengths.max() > 0 else 1.0

        X = np.zeros((n, FEATURE_DIM))
        for i in range(n):
            tag = arg_tags[i] if i < len(arg_tags) else "BACKGROUND"
            one_hot = self._one_hot(tag)
            position_ratio = i / max(1, n - 1) if n > 1 else 0.0
            length_ratio = lengths[i] / max_len
            X[i] = np.concatenate([embeddings[i], one_hot, [position_ratio, length_ratio]])

        A = np.zeros((n, n))
        edges_dict: Dict[int, List[Tuple[int, str, float]]] = {i: [] for i in range(n)}
        for src, tgt, relation, confidence in edges:
            if 0 <= src < n and 0 <= tgt < n:
                A[src, tgt] = max(A[src, tgt], confidence)
                edges_dict[src].append((tgt, relation, confidence))

        return GraphResult(X=X, A=A, edges_dict=edges_dict, arg_tags=arg_tags, feature_dim=FEATURE_DIM)


def build_graph(sentences, embeddings, edges, arg_tags) -> GraphResult:
    """Legacy functional wrapper for backward compatibility."""
    return DiscourseGraphBuilder().build(sentences, embeddings, edges, arg_tags)
