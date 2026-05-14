from datetime import datetime, time
import pytz
from config.settings import SESSIONS

UTC = pytz.utc

def utc_now() -> datetime:
    return datetime.now(UTC)

def in_session(symbol: str) -> bool:
    cfg = SESSIONS.get(symbol)
    if not cfg: return True
    now = utc_now().time().replace(second=0, microsecond=0)
    s, e = _t(cfg["start"]), _t(cfg["end"])
    return (s <= now <= e) if s < e else (now >= s or now <= e)

def is_weekend() -> bool:
    return utc_now().weekday() >= 5

def is_friday_close() -> bool:
    n = utc_now()
    return n.weekday() == 4 and n.hour >= 20

def _t(s):
    h, m = map(int, s.split(":"))
    return time(h, m)
