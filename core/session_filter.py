# ═══════════════════════════════════════════════════════════════════
#  core/session_filter.py  —  Advanced Session & Time Filter
#
#  US30 and NAS100 are US equity indices.
#  Key times (UTC):
#    08:00  London open  — early momentum
#    12:00  London/NY overlap starts
#    13:30  NYSE open  — highest volume, best setups
#    16:00  NYSE midday — sometimes quieter
#    20:00  NYSE close  — avoid last 30 min (erratic)
#    21:00  After-hours — no trading
#
#  Avoid:
#    • First 5 min of NYSE open (13:30–13:35) — chaotic
#    • Last 30 min NYSE (19:30–20:00) — closing imbalance
#    • Friday after 19:00 UTC — weekend gap risk
#    • Known high-impact news windows (FOMC, NFP, CPI)
# ═══════════════════════════════════════════════════════════════════
from datetime import datetime, time
import pytz
from utils.logger import get_logger

log = get_logger("SessionFilter")
UTC = pytz.utc

# High-impact news times (UTC) — avoid ±5 min around these
# Format: (hour, minute, label)
NEWS_BLACKOUT = [
    (13, 30, "NYSE_OPEN"),    # NYSE open — let it settle
    (14, 0,  "FOMC_COMMON"),  # Common FOMC announcement time
    (18, 30, "NFP_CPI"),      # NFP / CPI often at 13:30 ET = 18:30 UTC
]
BLACKOUT_MINUTES = 5   # minutes either side of news


class SessionFilter:

    def is_tradeable(self, symbol: str, mode: str = "SCALP") -> tuple[bool, str]:
        """
        Returns (tradeable: bool, reason: str).
        mode: SCALP or SWING (swing is slightly more permissive on timing)
        """
        now = datetime.now(UTC)

        # ── Weekend ───────────────────────────────────────────────
        if now.weekday() >= 5:
            return False, "Weekend"

        # ── Friday close guard ────────────────────────────────────
        if now.weekday() == 4 and now.hour >= 19:
            return False, "Friday close — weekend gap risk"

        # ── Core hours check ──────────────────────────────────────
        t = now.time()
        in_core = time(8, 0) <= t <= time(20, 30)
        if not in_core:
            return False, f"Outside trading hours ({t.strftime('%H:%M')} UTC)"

        # ── NYSE open chaos (scalp only) ──────────────────────────
        if mode == "SCALP":
            if time(13, 30) <= t <= time(13, 35):
                return False, "NYSE open chaos window (13:30–13:35)"

        # ── Pre-close chop ────────────────────────────────────────
        if mode == "SCALP" and t >= time(19, 45):
            return False, "Pre-close chop window"

        # ── News blackout ─────────────────────────────────────────
        for bh, bm, label in NEWS_BLACKOUT:
            news_t = time(bh, bm)
            diff_min = abs((now.hour * 60 + now.minute) - (bh * 60 + bm))
            if diff_min <= BLACKOUT_MINUTES:
                return False, f"News blackout: {label} ±{BLACKOUT_MINUTES}min"

        return True, "OK"

    def session_quality(self) -> str:
        """Return session quality label for logging."""
        now = datetime.now(UTC)
        t   = now.time()
        if time(13, 30) <= t <= time(17, 0):
            return "PRIME"       # NYSE open + peak volume
        if time(12, 0) <= t <= time(13, 30):
            return "OVERLAP"     # London/NY overlap
        if time(8, 0)  <= t <= time(12, 0):
            return "LONDON"      # London session
        if time(17, 0) <= t <= time(20, 0):
            return "NY_AFTERNOON"
        return "OFF"

    def best_scalp_window(self) -> bool:
        """True during the highest-probability scalp windows."""
        now = datetime.now(UTC)
        t   = now.time()
        # Best scalp: first 2h of NYSE + overlap
        return (time(12, 0) <= t <= time(16, 0) or
                time(13, 35) <= t <= time(15, 30))

    def best_swing_window(self) -> bool:
        """True during optimal swing entry windows."""
        now = datetime.now(UTC)
        t   = now.time()
        return time(8, 0) <= t <= time(19, 30)
