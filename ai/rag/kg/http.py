"""HTTP JSON adapter for external services."""
import json
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


def fetch_json(request, timeout=20, attempts=3):
    for attempt in range(attempts):
        delay = 2 ** attempt
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            status = exc.code
            retry_after = exc.headers.get("Retry-After")
            exc.close()
            if status not in (408, 429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise RuntimeError(f"HTTP {status}") from None
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    try:
                        delay = max(delay, (parsedate_to_datetime(retry_after)
                                            - datetime.now(timezone.utc)).total_seconds())
                    except (ValueError, TypeError, OverflowError):
                        pass
                if delay > 60:
                    raise RuntimeError(f"HTTP {status}: retry after {delay:.0f}s") from None
        except (URLError, TimeoutError):
            if attempt == attempts - 1:
                raise RuntimeError("HTTP connection failed or timed out") from None
        time.sleep(delay)
