"""
Who may use the web app, and how much.

A public URL means strangers can spend your OpenAI credit and Pinecone rerank quota. Two guards:
a shared password (APP_PASSWORD), and question limits per browser session and per day.

The daily count lives in memory: it is shared by every visitor, but starts again at 0 when the
app restarts, and each replica would keep its own. Also set a monthly budget in your OpenAI account.
"""

import hmac
import threading
from datetime import datetime, timezone

import config

WRONG_PASSWORD_DELAY = 1   # seconds: slows down guessing


def password_matches(typed):
    # compare_digest takes the same time wherever the first difference is, so timing reveals nothing
    return bool(config.APP_PASSWORD) and hmac.compare_digest(typed.encode(), config.APP_PASSWORD.encode())


class DailyCounter:
    """Counts questions per UTC day. The lock matters: Streamlit runs each visitor in its own thread."""

    def __init__(self):
        self.lock = threading.Lock()
        self.day, self.used = None, 0

    def take(self, limit, today=None):
        """Use one question. False if today's limit is already used up."""
        today = today or datetime.now(timezone.utc).date().isoformat()
        with self.lock:
            if today != self.day:
                self.day, self.used = today, 0
            if self.used >= limit:
                return False
            self.used += 1
            return True


DAILY = DailyCounter()   # one for the whole app: imported modules are shared by all sessions
