"""Turning a token list into training batches (Chapters 3 and 5)."""
import torch


def train_val_split(ids: list[int], val_fraction: float = 0.1):
    data = torch.tensor(ids, dtype=torch.long)
    n = int(len(data) * (1 - val_fraction))
    return data[:n], data[n:]


def get_batch(data: torch.Tensor, batch_size: int, context_length: int, generator=None):
    """Sample `batch_size` windows; targets are the inputs shifted left by one token."""
    ix = torch.randint(len(data) - context_length - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + context_length] for i in ix])
    y = torch.stack([data[i + 1:i + context_length + 1] for i in ix])
    return x, y
