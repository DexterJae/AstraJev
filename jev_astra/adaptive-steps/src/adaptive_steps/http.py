"""One small JSON POST helper, so tests can replace the network with a function."""
from __future__ import annotations

import time

TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}


def post_json(url, *, headers, payload, timeout, retries=2):
    """POST ``payload`` as JSON and return the decoded JSON body.

    Timeouts, connection errors and the status codes in ``TRANSIENT_STATUS`` are
    retried up to ``retries`` times. Errors carry only the status code or
    exception type: a gateway's error body can echo credentials, so it is never
    included in a message or a log.
    """
    import httpx
    for attempt in range(retries + 1):
        last = attempt == retries
        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=timeout, follow_redirects=False)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            if last or exc.response.status_code not in TRANSIENT_STATUS:
                raise RuntimeError(f"HTTP {exc.response.status_code}") from None
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if last:
                raise RuntimeError(type(exc).__name__) from None
        except Exception as exc:
            raise RuntimeError(type(exc).__name__) from None
        time.sleep(2 * (attempt + 1))
