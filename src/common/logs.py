"""One log file per job, one JSON object per line."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

from . import paths


class JsonLines(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "job": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(job: str) -> logging.Logger:
    """get_logger('p4_dmpnn_CHEMBL204_butina_seed03') -> logs/<job>.log + stderr"""
    paths.LOGS.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(job)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handlers = [logging.FileHandler(paths.LOGS / f"{job}.log"), logging.StreamHandler(sys.stderr)]
    for handler in handlers:
        handler.setFormatter(JsonLines())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def event(logger: logging.Logger, msg: str, **fields) -> None:
    """event(log, 'epoch done', epoch=4, rmse=0.61, peak_vram_gib=1.4)"""
    logger.info(msg, extra={"fields": fields})
