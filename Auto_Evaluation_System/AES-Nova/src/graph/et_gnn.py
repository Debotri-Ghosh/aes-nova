"""Stage 4 (core): 2-layer GraphSAGE GNN (mean aggregation) over the
discourse graph, producing an essay-level embedding and three discourse
trait scores. Runs on CPU only."""
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

HIDDEN_DIM = 256
OUTPUT_DIM = 128


class SAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim * 2, out_dim)
        self.activation = nn.ReLU()

    def forward(self, h: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # Mean aggregation over neighbors: MEAN({h_j : j in N(i)})
        degree = A.sum(dim=1, keepdim=True).clamp(min=1.0)
        neighbor_mean = (A @ h) / degree
        combined = torch.cat([h, neighbor_mean], dim=-1)
        return self.activation(self.linear(combined))


class DiscourseGNN(nn.Module):
    """2-layer GraphSAGE: input_dim -> HIDDEN_DIM -> OUTPUT_DIM, followed
    by global mean pooling and three linear heads for discourse traits."""

    def __init__(self, input_dim: int = 391, hidden_dim: int = HIDDEN_DIM, output_dim: int = OUTPUT_DIM):
        super().__init__()
        self.input_dim = input_dim
        self.layer1 = SAGELayer(input_dim, hidden_dim)
        self.layer2 = SAGELayer(hidden_dim, output_dim)

        self.head_arg_clarity = nn.Linear(output_dim, 1)
        self.head_coherence = nn.Linear(output_dim, 1)
        self.head_org_structure = nn.Linear(output_dim, 1)

        torch.manual_seed(42)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, X: torch.Tensor, A: torch.Tensor):
        h1 = self.layer1(X, A)
        h2 = self.layer2(h1, A)
        z_essay = h2.mean(dim=0)  # global mean pooling -> R^128

        arg_clarity = torch.sigmoid(self.head_arg_clarity(z_essay)) * 10.0
        coherence = torch.sigmoid(self.head_coherence(z_essay)) * 10.0
        org_structure = torch.sigmoid(self.head_org_structure(z_essay)) * 10.0

        return z_essay, arg_clarity, coherence, org_structure

    def run(self, X: np.ndarray, A: np.ndarray, edges_dict=None) -> Dict:
        if X.shape[0] == 0:
            return {
                "essay_vector": [0.0] * OUTPUT_DIM,
                "arg_clarity": 5.0,
                "coherence": 5.0,
                "org_structure": 5.0,
            }

        if X.shape[1] != self.input_dim:
            # Rebuild model dynamically if feature_dim doesn't match (per spec:
            # input_dim must match GraphResult.feature_dim dynamically).
            self.__init__(input_dim=X.shape[1])

        X_t = torch.tensor(X, dtype=torch.float32)
        A_t = torch.tensor(A, dtype=torch.float32)

        self.eval()
        with torch.no_grad():
            z_essay, arg_clarity, coherence, org_structure = self.forward(X_t, A_t)

        return {
            "essay_vector": z_essay.tolist(),
            "arg_clarity": round(float(arg_clarity.item()), 2),
            "coherence": round(float(coherence.item()), 2),
            "org_structure": round(float(org_structure.item()), 2),
        }
