"""HTTP JSON adapter for external services."""
import json
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException, IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


def http_error_detail(exc):
    try:
        body = json.loads(exc.read(8192))
        message = body.get("error", body)["message"]
    except (ValueError, KeyError, TypeError, AttributeError, OSError, HTTPException):
        return ""
    return f": {message[:500]}" if isinstance(message, str) and message else ""


def fetch_json(request, timeout=20, attempts=3, *, retry_incomplete=False, include_error_detail=False):
    for attempt in range(attempts):
        delay = 2 ** attempt
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            status = exc.code
            retry_after = exc.headers.get("Retry-After")
            detail = http_error_detail(exc) if include_error_detail else ""
            exc.close()
            if status not in (408, 429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise RuntimeError(f"HTTP {status}{detail}") from None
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
        except (URLError, TimeoutError) as exc:
            if attempt == attempts - 1:
                if include_error_detail:
                    reason = exc.reason if isinstance(exc, URLError) else exc
                    raise RuntimeError(f"HTTP transport failed after {attempts} attempts: "
                                       f"{type(reason).__name__}: {str(reason)[:500]}") from None
                raise RuntimeError("HTTP connection failed or timed out") from None
        except IncompleteRead:
            if not retry_incomplete:
                raise
            if attempt == attempts - 1:
                raise RuntimeError("HTTP response body truncated") from None
        time.sleep(delay)
