"""Authenticated HTTP client for the instructor central market & evidence API."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class APIResponse:
    status_code: int | None
    body: dict[str, Any] | None
    error: str | None
    retry_after: float | None = None


class MarketAPIClient:
    """Bearer-authenticated JSON client that never leaks tokens into logs or errors."""

    def __init__(
        self,
        base_url: str,
        token: str,
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3].rstrip("/")
        self._token = token
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
        )

    def _headers(self, json_body: bool = False) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
        }
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    @staticmethod
    def _parse_retry_after(resp: httpx.Response) -> float | None:
        raw = resp.headers.get("Retry-After")
        if not raw:
            return None
        try:
            return max(0.0, float(raw.strip()))
        except ValueError:
            return None

    @staticmethod
    def _safe_json(resp: httpx.Response) -> dict[str, Any] | None:
        try:
            data = resp.json()
            return data if isinstance(data, dict) else {"data": data}
        except ValueError:
            return None

    def get_session(self) -> APIResponse:
        try:
            resp = self._client.get("/v1/session", headers=self._headers())
            body = self._safe_json(resp)
            err = None if resp.status_code == 200 else f"HTTP {resp.status_code}: {body or resp.text[:200]}"
            return APIResponse(
                status_code=resp.status_code,
                body=body,
                error=err,
                retry_after=self._parse_retry_after(resp),
            )
        except httpx.HTTPError as exc:
            return APIResponse(status_code=None, body=None, error=f"transport_error: {type(exc).__name__}")

    def get_bars(self, limit: int = 750) -> APIResponse:
        try:
            resp = self._client.get(
                "/v1/bars",
                params={"limit": int(limit)},
                headers=self._headers(),
            )
            body = self._safe_json(resp)
            err = None if resp.status_code == 200 else f"HTTP {resp.status_code}: {body or resp.text[:200]}"
            return APIResponse(
                status_code=resp.status_code,
                body=body,
                error=err,
                retry_after=self._parse_retry_after(resp),
            )
        except httpx.HTTPError as exc:
            return APIResponse(status_code=None, body=None, error=f"transport_error: {type(exc).__name__}")

    def post_prediction(self, payload: dict[str, Any]) -> APIResponse:
        try:
            resp = self._client.post(
                "/v1/predictions",
                json=payload,
                headers=self._headers(json_body=True),
            )
            body = self._safe_json(resp)
            ok = resp.status_code in (200, 201)
            err = None if ok else f"HTTP {resp.status_code}: {body or resp.text[:200]}"
            return APIResponse(
                status_code=resp.status_code,
                body=body,
                error=err,
                retry_after=self._parse_retry_after(resp),
            )
        except httpx.HTTPError as exc:
            return APIResponse(status_code=None, body=None, error=f"transport_error: {type(exc).__name__}")

    def post_agent_event(self, payload: dict[str, Any]) -> APIResponse:
        try:
            resp = self._client.post(
                "/v1/agent-events",
                json=payload,
                headers=self._headers(json_body=True),
            )
            body = self._safe_json(resp)
            ok = resp.status_code in (200, 201)
            err = None if ok else f"HTTP {resp.status_code}: {body or resp.text[:200]}"
            return APIResponse(
                status_code=resp.status_code,
                body=body,
                error=err,
                retry_after=self._parse_retry_after(resp),
            )
        except httpx.HTTPError as exc:
            return APIResponse(status_code=None, body=None, error=f"transport_error: {type(exc).__name__}")

    def close(self) -> None:
        self._client.close()
