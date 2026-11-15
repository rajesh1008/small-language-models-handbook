"""Chapter 4: attention for four tokens, small enough to check with a pencil."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.model.attention import attention_weights  # noqa: E402

torch.set_printoptions(precision=3, sci_mode=False)
tokens = ["the", "chiller", "trips", "again"]
# Hand-picked 2-d queries and keys so the arithmetic is visible.
q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 2.0]])
k = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0], [0.0, 1.0]])
v = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])

w = attention_weights(q[None, None], k[None, None])[0, 0]
print("attention weights (row = query token):")
for t, row in zip(tokens, w):
    print(f"{t:>8}", row)
print("each row sums to:", w.sum(-1))
print("output for 'trips':", (w @ v)[2])
