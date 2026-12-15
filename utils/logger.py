"""Training logs with numbered output directories."""
import logging
from pathlib import Path


def create_run_directory(base):
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        directory = base if number == 1 else base.with_name(f'{base.name}_{number}')
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            number += 1


def build_logger(args):
    directory = Path(args.get('logdir', 'logs'))
    directory.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    formatter = logging.Formatter('%(levelname)s - %(message)s')
    for handler in [logging.FileHandler(directory / 'train.log'), logging.StreamHandler()]:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger, str(directory)
