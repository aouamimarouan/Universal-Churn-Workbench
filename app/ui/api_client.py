"""FastAPI HTTP client for the Churn Workbench UI.

All metrics, domain configs, inspection reports, and predictions come strictly
from the FastAPI backend. Returns plain-language errors rather than tracebacks
when the API is offline or returns an error status.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

API_URL = os.getenv("CHURN_API_URL", "http://127.0.0.1:8000")


def _use_inprocess_api() -> bool:
    """Use FastAPI in-process ASGI client on Streamlit Cloud or when explicitly requested."""
    mode = os.getenv("CHURN_API_MODE", "").strip().lower()
    if mode == "inprocess":
        return True
    if mode == "http":
        return False
    # Auto-enable on Streamlit Community Cloud when no external CHURN_API_URL is configured
    if Path("/mount/src").exists() and not os.getenv("CHURN_API_URL", "").strip():
        return True
    return False


@lru_cache(maxsize=1)
def _get_inprocess_client() -> Any:
    from fastapi.testclient import TestClient
    from app.api import app as fastapi_app

    return TestClient(fastapi_app)


def _send(method: str, path: str, timeout: float, **kwargs: Any) -> httpx.Response:
    if _use_inprocess_api():
        client = _get_inprocess_client()
        return client.request(method, path, **kwargs)
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        return client.request(method, f"{API_URL}{path}", **kwargs)


@dataclass
class ApiResult:
    ok: bool
    data: Any = None
    error: str | None = None
    status_code: int | None = None


def _friendly_http_error(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        detail = body.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, list) and detail:
            first = detail[0]
            loc = ".".join(str(x) for x in first.get("loc", []))
            msg = first.get("msg", "Invalid input")
            return f"{loc}: {msg}" if loc else str(msg)
    except Exception:
        pass
    return f"Request failed with status {resp.status_code}."


def _friendly_network_error(exc: Exception) -> str:
    if isinstance(exc, httpx.ConnectError):
        return f"Cannot connect to the API server at {API_URL}. Make sure FastAPI is running."
    if isinstance(exc, httpx.TimeoutException):
        return "The API server took too long to respond. Please try again."
    return f"Unable to reach the API server: {exc}"


def get_health() -> ApiResult:
    try:
        resp = _send("GET", "/health", timeout=2.5)
        if resp.status_code == 200:
            return ApiResult(ok=True, data=resp.json(), status_code=200)
        return ApiResult(ok=False, error=_friendly_http_error(resp), status_code=resp.status_code)
    except Exception as exc:
        return ApiResult(ok=False, error=_friendly_network_error(exc))


def list_domains() -> ApiResult:
    try:
        resp = _send("GET", "/domains", timeout=4.0)
        if resp.status_code == 200:
            return ApiResult(ok=True, data=resp.json(), status_code=200)
        return ApiResult(ok=False, error=_friendly_http_error(resp), status_code=resp.status_code)
    except Exception as exc:
        return ApiResult(ok=False, error=_friendly_network_error(exc))


def predict_single(domain_id: str, features: dict[str, Any]) -> ApiResult:
    try:
        resp = _send(
            "POST",
            f"/domains/{domain_id}/predict",
            timeout=15.0,
            json={"features": features},
        )
        if resp.status_code == 200:
            return ApiResult(ok=True, data=resp.json(), status_code=200)
        return ApiResult(ok=False, error=_friendly_http_error(resp), status_code=resp.status_code)
    except Exception as exc:
        return ApiResult(ok=False, error=_friendly_network_error(exc))


def predict_batch(domain_id: str, records: list[dict[str, Any]]) -> ApiResult:
    try:
        resp = _send(
            "POST",
            f"/domains/{domain_id}/predict-batch",
            timeout=60.0,
            json={"records": records},
        )
        if resp.status_code == 200:
            return ApiResult(ok=True, data=resp.json(), status_code=200)
        return ApiResult(ok=False, error=_friendly_http_error(resp), status_code=resp.status_code)
    except Exception as exc:
        return ApiResult(ok=False, error=_friendly_network_error(exc))


def inspect_csv(file_name: str, file_bytes: bytes, target_col: str) -> ApiResult:
    try:
        resp = _send(
            "POST",
            "/domains/inspect",
            timeout=20.0,
            files={"file": (file_name, file_bytes, "text/csv")},
            data={"target_col": target_col},
        )
        if resp.status_code == 200:
            return ApiResult(ok=True, data=resp.json(), status_code=200)
        return ApiResult(ok=False, error=_friendly_http_error(resp), status_code=resp.status_code)
    except Exception as exc:
        return ApiResult(ok=False, error=_friendly_network_error(exc))


def train_domain(
    file_name: str,
    file_bytes: bytes,
    domain_name: str,
    target_col: str,
    selected_features: list[str],
    value_column: str,
    retention_cost: float,
    saved_customer_value: float,
    save_rate: float,
    description: str,
) -> ApiResult:
    try:
        resp = _send(
            "POST",
            "/domains/train",
            timeout=90.0,
            files={"file": (file_name, file_bytes, "text/csv")},
            data={
                "domain_name": domain_name,
                "target_col": target_col,
                "selected_features_json": json.dumps(selected_features),
                "value_column": value_column,
                "retention_cost": str(retention_cost),
                "saved_customer_value": str(saved_customer_value),
                "save_rate": str(save_rate),
                "description": description,
            },
        )
        if resp.status_code == 200:
            return ApiResult(ok=True, data=resp.json(), status_code=200)
        return ApiResult(ok=False, error=_friendly_http_error(resp), status_code=resp.status_code)
    except Exception as exc:
        return ApiResult(ok=False, error=_friendly_network_error(exc))


def delete_domain(domain_id: str) -> ApiResult:
    try:
        resp = _send("DELETE", f"/domains/{domain_id}", timeout=15.0)
        if resp.status_code == 200:
            return ApiResult(ok=True, data=resp.json(), status_code=200)
        return ApiResult(ok=False, error=_friendly_http_error(resp), status_code=resp.status_code)
    except Exception as exc:
        return ApiResult(ok=False, error=_friendly_network_error(exc))
