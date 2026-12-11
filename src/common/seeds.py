"""One call that seeds every generator a run touches."""
from __future__ import annotations

import os
import random


def set_all_seeds(seed: int, deterministic: bool = True) -> dict:
    """Returns what it set, so the caller can log it into the run record."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    record = {"seed": seed, "python": True, "deterministic_requested": deterministic}

    import numpy as np
    np.random.seed(seed)
    record["numpy"] = True

    try:
        import torch
    except ImportError:
        record["torch"] = False
        return record

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        record["cuda"] = True
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    record["torch"] = True
    return record
