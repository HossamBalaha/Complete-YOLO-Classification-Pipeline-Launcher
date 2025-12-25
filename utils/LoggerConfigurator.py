"""LoggerConfigurator: centralize logging setup for the pipeline.

Provides configure_logger(level) which sets sensible defaults for third-party noisy libraries
(ultralytics, matplotlib, PIL, tqdm, etc.) and returns the root logger.
"""
from pathlib import Path
import logging
import os


def ConfigureLogger(level: str = "ERROR"):
    """Configure loggers for common libraries and return the root logger.

    Args:
        level: logging level name as string ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL").

    Returns:
        logging.Logger: configured root logger.

    Raises:
        ValueError: if provided level is not a recognized logging level.
    """
    levelName = str(level).upper()
    if (levelName not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")):
        raise ValueError(f"Invalid log level: {level}")
    rootLogger = logging.getLogger()
    rootLogger.setLevel(getattr(logging, levelName))

    # Silence commonly noisy third-party loggers.
    for noisy in ("ultralytics", "matplotlib", "PIL", "tqdm", "urllib3", "PIL.PngImagePlugin"):
        try:
            logging.getLogger(noisy).setLevel(logging.ERROR)
        except Exception:
            pass

    # Ensure simple console handler is present.
    if (not any(isinstance(h, logging.StreamHandler) for h in rootLogger.handlers)):
        ch = logging.StreamHandler()
        ch.setLevel(getattr(logging, levelName))
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        ch.setFormatter(formatter)
        rootLogger.addHandler(ch)

    # Optionally disable noisy progress bars printed to stderr by setting an env var used by some libs.
    os.environ.setdefault("PYTHONWARNINGS", "ignore")

    return rootLogger
