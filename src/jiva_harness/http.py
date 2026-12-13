"""Minimal JSON-over-HTTPS transport (stdlib only), injectable for tests."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable

Transport = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


class HTTPRequestError(RuntimeError):
    def __init__(self, url: str, status: int | None, body: str):
        super().__init__(f"{url} -> {status}: {body[:300]}")
        self.status, self.body = status, body


def post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json", **headers}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise HTTPRequestError(url, exc.code, exc.read().decode("utf-8", "replace")) from None
    except urllib.error.URLError as exc:
        raise HTTPRequestError(url, None, str(exc.reason)) from None
