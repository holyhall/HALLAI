import logging
import sys
from logging.handlers import RotatingFileHandler


def redirect(path):
    logger = logging.getLogger("hall.runtime." + path.stem)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = RotatingFileHandler(
        path, maxBytes=2 * 1024**2, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)

    class Stream:
        encoding = "utf-8"

        def write(self, text):
            for line in text.rstrip().splitlines():
                logger.info("%s", line)
            return len(text)

        def flush(self):
            handler.flush()

        def isatty(self):
            return False

    sys.stdout = sys.stderr = Stream()
