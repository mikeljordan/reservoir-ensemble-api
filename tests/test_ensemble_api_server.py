"""Integration tests for the REST API. Run them with:  python -m pytest -q

Every test sends real HTTP requests to a server running on a free local port.
"""
import http.client
import json
import threading
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pytest

from ensemble_api_server import MAX_BODY_BYTES, EnsembleAPIServer, build_demo_store

TOKEN = "test-token"


@pytest.fixture(scope="module")
def api():
    """Start the server in a background thread and yield its base URL."""
    server = EnsembleAPIServer(("127.0.0.1", 0), token=TOKEN, store=build_demo_store())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def call(api, method, path, *, token=TOKEN, body=None, headers=None):
    """Send one request and return (status, headers, decoded JSON body)."""
    headers = dict(headers or {})
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(api + path, data=body, headers=headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, response.headers, json.load(response)
    except HTTPError as error:
        return error.code, error.headers, json.load(error)


# --- health and authentication ---------------------------------------------

def test_health_check_needs_no_token(api):
    status, _, body = call(api, "GET", "/health", token=None)
    assert status == 200
    assert body["status"] == "ok"


@pytest.mark.parametrize("token", [None, "wrong-token"])
def test_missing_or_wrong_token_is_rejected(api, token):
    status, headers, body = call(api, "GET", "/api/v1/ensembles", token=token)
    assert status == 401
    assert headers["WWW-Authenticate"].startswith("Bearer")
    assert body == {"error": "missing or invalid token"}


# --- ensembles and pagination ----------------------------------------------

def test_list_ensembles(api):
    status, headers, body = call(api, "GET", "/api/v1/ensembles")
    assert status == 200
    assert headers["Content-Type"] == "application/json"
    assert body == {"items": [{"id": "prior", "n_realizations": 50},
                              {"id": "posterior", "n_realizations": 50}]}


def test_pagination_returns_every_realization_exactly_once(api):
    seen, page = [], 1
    while page is not None:
        status, _, body = call(api, "GET",
                               f"/api/v1/ensembles/prior/vectors/FOPR?page={page}&page_size=15")
        assert status == 200
        assert len(body["dates"]) == 36
        assert body["total"] == 50
        seen += [real["realization"] for real in body["realizations"]]
        page = body["next_page"]
    assert seen == list(range(50))


def test_failed_realization_has_null_values(api):
    _, _, body = call(api, "GET", "/api/v1/ensembles/prior/vectors/FOPR?page=18&page_size=1")
    values = body["realizations"][0]["values"]
    assert body["realizations"][0]["realization"] == 17
    assert values[-6:] == [None] * 6
    assert None not in values[:-6]


@pytest.mark.parametrize("query", ["page=0", "page=abc", "page_size=0", "page_size=101"])
def test_invalid_pagination_parameters_return_400(api, query):
    status, _, body = call(api, "GET", f"/api/v1/ensembles/prior/vectors/FOPR?{query}")
    assert status == 400
    assert "error" in body


@pytest.mark.parametrize("path", [
    "/api/v1/ensembles/unknown/vectors/FOPR",
    "/api/v1/ensembles/prior/vectors/FWPR",
    "/api/v1/observations/FWPR",
    "/api/v1/does-not-exist",
])
def test_unknown_resources_return_404(api, path):
    status, _, body = call(api, "GET", path)
    assert status == 404
    assert "error" in body


# --- observations ----------------------------------------------------------

def test_observations(api):
    status, _, body = call(api, "GET", "/api/v1/observations/FOPR")
    assert status == 200
    assert body["unit"] == "Sm3/day"
    assert len(body["dates"]) == len(body["values"]) == len(body["std"]) == 9
    assert all(s > 0 for s in body["std"])


# --- results ---------------------------------------------------------------

def test_post_result_returns_201(api):
    payload = json.dumps({"ensemble": "posterior", "p50": 2881.3}).encode()
    status, _, body = call(api, "POST", "/api/v1/results", body=payload,
                           headers={"Content-Type": "application/json"})
    assert status == 201
    assert body == {"status": "received", "fields": ["ensemble", "p50"]}


@pytest.mark.parametrize("payload", [b"not json", b"[1, 2, 3]", b""])
def test_post_result_rejects_bodies_that_are_not_json_objects(api, payload):
    status, _, body = call(api, "POST", "/api/v1/results", body=payload)
    assert status == 400
    assert "error" in body


def test_oversized_body_is_refused_before_it_is_read(api):
    url = urlsplit(api)
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=5)
    conn.putrequest("POST", "/api/v1/results")
    conn.putheader("Authorization", f"Bearer {TOKEN}")
    conn.putheader("Content-Length", str(MAX_BODY_BYTES + 1))
    conn.endheaders()
    response = conn.getresponse()
    assert response.status == 413
    conn.close()


# --- HTTP semantics --------------------------------------------------------

@pytest.mark.parametrize("method, path, allowed", [
    ("DELETE", "/api/v1/ensembles", "GET"),
    ("GET", "/api/v1/results", "POST"),
])
def test_wrong_method_returns_405_with_allow_header(api, method, path, allowed):
    status, headers, _ = call(api, method, path)
    assert status == 405
    assert headers["Allow"] == allowed


def test_request_id_is_echoed_or_generated(api):
    _, headers, _ = call(api, "GET", "/health", headers={"X-Request-ID": "trace-42"})
    assert headers["X-Request-ID"] == "trace-42"
    _, headers, _ = call(api, "GET", "/health")
    assert len(headers["X-Request-ID"]) == 12
