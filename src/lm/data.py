"""Phase 7: SMILES to tokenised tensors, on the frozen Phase 3 splits.

Tokenisation happens once per endpoint and is reused across all five splits and
three seeds, because the tokens do not depend on the split. On the largest
endpoint that is 5,554 molecules tokenised once instead of fifteen times.

Truncation is at `max_length` and the count is returned rather than swallowed:
D32 records eight molecules that exceed 512 tokens, and the split indices are
frozen, so they must still receive a prediction.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from src.models import features as F


class TokenCache:
    """Tokenised ids and masks for one endpoint, built once."""

    def __init__(self, eid: str, tokenizer, max_length: int):
        d = F.load_labels(eid)
        self.eid = eid
        self.task = d["task"]
        self.labels = np.asarray(d["y"], dtype=np.float64)
        self.censored = np.asarray(d["censored"], dtype=np.int8)
        self.groups = d["groups"]
        enc = tokenizer(list(d["smiles"]), truncation=True, max_length=max_length,
                        padding=False)
        self.ids = [np.asarray(x, dtype=np.int64) for x in enc["input_ids"]]
        self.n_truncated = int(sum(len(x) >= max_length for x in self.ids))
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.ids)


class IndexedSmiles(Dataset):
    """A view on the cache for one set of row indices."""

    def __init__(self, cache: TokenCache, idx, y=None):
        self.cache = cache
        self.idx = np.asarray(idx, dtype=np.int64)
        self.y = None if y is None else np.asarray(y, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i):
        r = int(self.idx[i])
        item = {"input_ids": torch.from_numpy(self.cache.ids[r]), "row_index": r}
        if self.y is not None:
            item["label"] = torch.tensor(self.y[i], dtype=torch.float32)
        return item


def collate(batch, pad_id: int):
    """Pad to the longest sequence IN THE BATCH, not to max_length.

    Padding to 512 everywhere would multiply the compute by roughly ten, since
    the median molecule is 49 tokens and only one endpoint approaches the limit.
    """
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = b["input_ids"]
        mask[i, :L] = 1
    out = {"input_ids": ids, "attention_mask": mask,
           "row_index": torch.tensor([b["row_index"] for b in batch])}
    if "label" in batch[0]:
        out["label"] = torch.stack([b["label"] for b in batch])
    return out
