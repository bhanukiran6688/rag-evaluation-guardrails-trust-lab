import logging
from typing import Optional

from app.core.config import Settings, get_settings


def configure_logging(settings: Optional[Settings] = None) -> None:
    active_settings = settings or get_settings()
    level_name = active_settings.log_level.upper()
    level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
