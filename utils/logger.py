import logging, os, sys
from datetime import datetime
import colorlog

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
os.makedirs(LOG_DIR, exist_ok=True)

def _safestream():
    """Return a stream that can handle unicode on Windows cp1252 consoles."""
    import io
    # If stdout encoding can't handle unicode, wrap it
    if sys.stdout.encoding and sys.stdout.encoding.upper() in ("CP1252", "ASCII"):
        return io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    return sys.stdout

def get_logger(name: str) -> logging.Logger:
    lg = logging.getLogger(name)
    if lg.handlers:
        return lg
    lg.setLevel(logging.DEBUG)

    ch = colorlog.StreamHandler(stream=_safestream())
    ch.setLevel(logging.INFO)
    ch.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        log_colors={"DEBUG":"cyan","INFO":"green","WARNING":"yellow",
                    "ERROR":"red","CRITICAL":"bold_red"}))

    fh = logging.FileHandler(
        os.path.join(LOG_DIR, f"ats_{datetime.now():%Y%m%d}.log"),
        encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"))

    lg.addHandler(ch)
    lg.addHandler(fh)
    return lg
