"""Stage 4 — RST discourse parsing + 2-layer GraphSAGE over sentence nodes.

Node features (391-d): x_i = [MiniLM emb (384) || one-hot argument role (5) || i/N (1) || len_i/mean_len (1)]
Layer:  h_i^(k) = ReLU(W · [h_i^(k-1) || MEAN({h_j^(k-1) : j in N(i)})])   391 -> 256 -> 128
Readout: mean pool -> 3 heads (128 -> 1, sigmoid * 10): arg_clarity, coherence, org_structure.
"""
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from pipeline.common import MODELS_DIR, cosine, words
from pipeline.stage1b_argument import ROLES

DEVICE = torch.device("cpu")
FEATURE_DIM = 384 + len(ROLES) + 1 + 1  # 391
HEADS = ("arg_clarity", "coherence", "org_structure")
WEIGHTS_PATH = MODELS_DIR / "graphsage_weights.pt"

# Checked in this order; the first relation whose cue opens sentence i+1 wins.
RELATION_CUES = [
    ("ELABORATION", ["furthermore", "in addition", "additionally", "also", "moreover", "besides", "what is more"]),
    ("CONTRAST", ["however", "but", "on the other hand", "in contrast", "nevertheless", "yet", "although", "while"]),
    ("CAUSATION", ["because", "therefore", "thus", "as a result", "consequently", "since", "due to", "hence"]),
    ("EVIDENCE", ["for example", "for instance", "such as", "specifically", "to illustrate", "in particular",
                  "namely"]),
    ("SEQUENCE", ["first", "second", "third", "then", "next", "finally", "subsequently", "afterward"]),
    ("CONCESSION", ["although", "even though", "despite", "while it is true", "admittedly", "granted that"]),
]
RELATIONS = [r for r, _ in RELATION_CUES]
CUE_WINDOW = 4  # connectives are only recognised within the first few words of the sentence


class RSTParser:
    ELABORATION_SIM = 0.65
    CONTRAST_SIM = 0.30

    def _cue_relation(self, sentence: str) -> Optional[str]:
        opening = " ".join(w.lower() for w in words(sentence)[:CUE_WINDOW + 3])
        head_words = opening.split()[:CUE_WINDOW]
        for relation, cues in RELATION_CUES:
            for cue in cues:
                cue_words = cue.split()
                for start in range(len(head_words)):
                    if opening.split()[start:start + len(cue_words)] == cue_words:
                        return relation
        return None

    def parse(self, sentences: List[str], embeddings: Optional[np.ndarray] = None) -> List[dict]:
        if isinstance(sentences, str):
            raise TypeError("RSTParser.parse expects List[str]. Never join sentences into one string.")
        edges = []
        for i in range(len(sentences) - 1):
            relation = self._cue_relation(sentences[i + 1])
            if relation is not None:
                edges.append({"source": i, "target": i + 1, "relation": relation, "weight": 1.0, "method": "cue"})
                continue
            sim = cosine(embeddings[i], embeddings[i + 1]) if embeddings is not None else 0.5
            if sim >= self.ELABORATION_SIM:
                relation = "ELABORATION"
            elif sim <= self.CONTRAST_SIM:
                relation = "CONTRAST"
            else:
                relation = "SEQUENCE"
            edges.append({"source": i, "target": i + 1, "relation": relation,
                          "weight": round(max(0.1, sim), 4), "method": "cosine"})
        return edges


def node_features(sentences: List[str], embeddings: np.ndarray, roles: List[str]) -> np.ndarray:
    n = len(sentences)
    lengths = np.array([max(1, len(words(s))) for s in sentences], dtype=np.float32)
    mean_len = float(lengths.mean()) if n else 1.0
    X = np.zeros((n, FEATURE_DIM), dtype=np.float32)
    for i in range(n):
        X[i, :384] = embeddings[i]
        X[i, 384 + ROLES.index(roles[i] if i < len(roles) else "BACKGROUND")] = 1.0
        X[i, 389] = i / n
        X[i, 390] = lengths[i] / mean_len
    return X


def adjacency(n: int, edges: List[dict], offset: int = 0):
    """Undirected weighted edges (index pairs, weights) so information flows both ways along the discourse."""
    rows, cols, vals = [], [], []
    for e in edges:
        s, t, w = e["source"] + offset, e["target"] + offset, float(e["weight"])
        rows += [s, t]
        cols += [t, s]
        vals += [w, w]
    return rows, cols, vals


def row_normalised(rows, cols, vals, n: int) -> torch.Tensor:
    if not rows:
        return torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long), torch.zeros(0), (n, n), check_invariants=False)
    idx = torch.tensor([rows, cols], dtype=torch.long)
    v = torch.tensor(vals, dtype=torch.float32)
    deg = torch.zeros(n).index_add_(0, idx[0], v).clamp(min=1e-8)
    return torch.sparse_coo_tensor(idx, v / deg[idx[0]], (n, n), check_invariants=False).coalesce()


class SAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(2 * in_dim, out_dim)

    def forward(self, h: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        neighbour_mean = torch.sparse.mm(A, h)
        return torch.relu(self.linear(torch.cat([h, neighbour_mean], dim=-1)))


class GraphSAGEEncoder(nn.Module):
    def __init__(self, in_dim: int = FEATURE_DIM, hidden: int = 256, out: int = 128, dropout: float = 0.1):
        super().__init__()
        self.layer1 = SAGELayer(in_dim, hidden)
        self.layer2 = SAGELayer(hidden, out)
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({h: nn.Linear(out, 1) for h in HEADS})

    def forward(self, X: torch.Tensor, A: torch.Tensor, graph_index: torch.Tensor = None, num_graphs: int = 1):
        h = self.dropout(self.layer1(X, A))
        node_emb = self.layer2(h, A)
        if graph_index is None:
            graph_index = torch.zeros(X.shape[0], dtype=torch.long)
        counts = torch.zeros(num_graphs).index_add_(0, graph_index, torch.ones(X.shape[0])).clamp(min=1)
        pooled = torch.zeros(num_graphs, node_emb.shape[1]).index_add_(0, graph_index, node_emb) / counts[:, None]
        scores = torch.cat([torch.sigmoid(self.heads[name](pooled)) * 10 for name in HEADS], dim=1)
        return scores, node_emb, pooled


class DiscourseGNN:
    """Loads trained weights once; falls back to a seeded random init (reported as trained=False)."""

    def __init__(self, weights_path=WEIGHTS_PATH):
        torch.manual_seed(42)
        self.parser = RSTParser()
        self.model = GraphSAGEEncoder().to(DEVICE)
        self.trained = False
        if weights_path.exists():
            state = torch.load(weights_path, map_location=DEVICE)
            self.model.load_state_dict(state["model"] if "model" in state else state)
            self.trained = True
        self.model.eval()

    def _tensors(self, sentences, embeddings, roles):
        edges = self.parser.parse(sentences, embeddings)
        X = torch.from_numpy(node_features(sentences, embeddings, roles))
        A = row_normalised(*adjacency(len(sentences), edges), len(sentences))
        return X, A, edges

    def analyze(self, sentences: List[str], embeddings: np.ndarray, roles: List[str]) -> dict:
        if not sentences:
            return {"arg_clarity": 0.0, "coherence": 0.0, "org_structure": 0.0, "edges": [],
                    "node_embeddings": np.zeros((0, 128)), "essay_vector": np.zeros(128), "trained": self.trained}
        X, A, edges = self._tensors(sentences, embeddings, roles)
        with torch.no_grad():
            scores, node_emb, pooled = self.model(X, A)
        relation_counts = {r: 0 for r in RELATIONS}
        for e in edges:
            relation_counts[e["relation"]] += 1
        return {
            **{name: round(float(scores[0, k]), 2) for k, name in enumerate(HEADS)},
            "node_embeddings": node_emb.numpy(),
            "essay_vector": pooled[0].numpy(),
            "edges": edges,
            "relation_counts": relation_counts,
            "feature_dim": int(X.shape[1]),
            "trained": self.trained,
        }

    def saliency(self, sentences: List[str], embeddings: np.ndarray, roles: List[str]) -> np.ndarray:
        """Gradient x input attribution: (N, 3) influence of each sentence node on each head."""
        if not sentences:
            return np.zeros((0, len(HEADS)))
        X, A, _ = self._tensors(sentences, embeddings, roles)
        X.requires_grad_(True)
        scores, _, _ = self.model(X, A)
        out = np.zeros((len(sentences), len(HEADS)))
        for k in range(len(HEADS)):
            grad, = torch.autograd.grad(scores[0, k], X, retain_graph=True)
            out[:, k] = (grad * X).abs().sum(dim=1).detach().numpy()
        return out
