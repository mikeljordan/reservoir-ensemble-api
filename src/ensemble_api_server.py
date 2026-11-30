r"""Reservoir Ensemble API: a small REST service for reservoir-simulation time series.

The service publishes synthetic production forecasts (two ensembles of
oil-rate decline curves) and the matching field observations as HTTP/JSON.
It is written with the Python standard library only and shows the building
blocks of a production data API:

* versioned, resource-oriented URLs (``/api/v1/...``)
* bearer-token authentication with a constant-time token check
* pagination through ``page`` / ``page_size`` and a ``next_page`` pointer
* consistent JSON error bodies with the correct status codes
  (400, 401, 404, 405, 413 and 500)
* an unauthenticated ``/health`` endpoint for liveness probes
* access logs with latency and an ``X-Request-ID`` for tracing requests

All data and credentials are synthetic and for demonstration only.

Endpoints
---------
======  ============================================  ===================================
Method  Path                                          Description
======  ============================================  ===================================
GET     /health                                       Liveness probe (no token needed)
GET     /api/v1/ensembles                             List the available ensembles
GET     /api/v1/ensembles/{ensemble}/vectors/{name}   One vector, paginated by realisation
GET     /api/v1/observations/{name}                   Observed values and their std. dev.
POST    /api/v1/results                               Submit an analysis result (JSON)
======  ============================================  ===================================

The only vector is ``FOPR`` (field oil production rate, in Sm3/day). Missing
values in a realisation are sent as JSON ``null``.

Usage
-----
Start the server (Python 3.10+, no third-party packages)::

    python src/ensemble_api_server.py               # http://127.0.0.1:8000
    python src/ensemble_api_server.py --port 8080
    API_TOKEN=my-secret python src/ensemble_api_server.py

Query it::

    curl -H "Authorization: Bearer practice-token" \
         "http://127.0.0.1:8000/api/v1/ensembles/prior/vectors/FOPR?page=1&page_size=5"

Stop it with Ctrl+C.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import math
import os
import random
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

__version__ = "1.0.0"

log = logging.getLogger("reservoir_ensemble_api")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEMO_TOKEN = "practice-token"   # override with the API_TOKEN environment variable

DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
MAX_BODY_BYTES = 1_000_000      # larger request bodies are refused with 413

N_REALIZATIONS = 50             # realisations per ensemble
N_MONTHS = 36                   # monthly report dates
START_DATE = date(2024, 1, 1)
UNIT = "Sm3/day"


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

Curve = list[float | None]      # one value per report date, None if missing


@dataclass(frozen=True)
class Ensemble:
    """A set of equally likely realisations of every simulated vector."""

    n_realizations: int
    vectors: dict[str, list[Curve]]     # vector name -> one curve per realisation


@dataclass(frozen=True)
class Observations:
    """Observed values of one vector and their standard deviations."""

    dates: list[date]
    values: list[float]
    std: list[float]


@dataclass(frozen=True)
class DataStore:
    """Everything the API serves, held in memory."""

    dates: list[date]
    unit: str
    ensembles: dict[str, Ensemble]
    observations: dict[str, Observations]   # vector name -> observations


def add_months(start: date, months: int) -> date:
    """Return the first day of the month that is ``months`` after ``start``."""
    m = start.month - 1 + months
    return date(start.year + m // 12, m % 12 + 1, 1)


def decline_curve(q0: float, tau: float, t_days: list[int]) -> Curve:
    """Exponential decline q(t) = q0 * exp(-t / tau), rounded to 0.1."""
    return [round(q0 * math.exp(-t / tau), 1) for t in t_days]


def sample_ensemble(seed: int, t_days: list[int], *, q0_median: float,
                    q0_sigma: float, tau_median: float, tau_sigma: float,
                    size: int = N_REALIZATIONS) -> list[Curve]:
    """Draw ``size`` decline curves with log-normally distributed q0 and tau.

    ``*_median`` is the median of each log-normal distribution and
    ``*_sigma`` the standard deviation of its logarithm.
    """
    rng = random.Random(seed)
    curves = []
    for _ in range(size):
        q0 = math.exp(rng.gauss(math.log(q0_median), q0_sigma))
        tau = math.exp(rng.gauss(math.log(tau_median), tau_sigma))
        curves.append(decline_curve(q0, tau, t_days))
    return curves


def build_demo_store() -> DataStore:
    """Generate the prior and posterior ensembles and the observations.

    The random seeds are fixed, so every run serves exactly the same numbers.
    """
    dates = [add_months(START_DATE, k) for k in range(N_MONTHS)]
    t_days = [(d - dates[0]).days for d in dates]

    prior = sample_ensemble(1, t_days, q0_median=5000.0, q0_sigma=0.25,
                            tau_median=700.0, tau_sigma=0.30)
    posterior = sample_ensemble(2, t_days, q0_median=5000.0, q0_sigma=0.06,
                                tau_median=610.0, tau_sigma=0.07)

    # Realisation 17 of the prior "crashed": it has no values for the last
    # six dates, so clients have to cope with gaps in the data.
    for k in range(N_MONTHS - 6, N_MONTHS):
        prior[17][k] = None

    # Noisy measurements of the "true" curve every third month for two years.
    truth = decline_curve(5000.0, 600.0, t_days)
    rng = random.Random(3)
    obs_idx = range(0, 25, 3)
    values = [round(truth[k] * (1.0 + rng.gauss(0.0, 0.03)), 1) for k in obs_idx]
    std = [round(max(0.05 * v, 50.0), 1) for v in values]

    return DataStore(
        dates=dates,
        unit=UNIT,
        ensembles={
            "prior": Ensemble(len(prior), {"FOPR": prior}),
            "posterior": Ensemble(len(posterior), {"FOPR": posterior}),
        },
        observations={"FOPR": Observations([dates[k] for k in obs_idx], values, std)},
    )


# ---------------------------------------------------------------------------
# Requests, responses and routing
# ---------------------------------------------------------------------------

class APIError(Exception):
    """An error that is sent to the client as ``{"error": message}``."""

    def __init__(self, status: HTTPStatus, message: str,
                 headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.headers = headers or {}


@dataclass(frozen=True)
class Request:
    """The parts of an HTTP request that an endpoint needs."""

    method: str
    path: str
    params: dict[str, str]          # values captured from the URL path
    query: dict[str, list[str]]
    body: bytes
    store: DataStore

    def query_int(self, name: str, default: int, *, minimum: int,
                  maximum: int | None = None) -> int:
        """Return an integer query parameter, or raise 400 if it is invalid."""
        raw = self.query.get(name, [str(default)])[0]
        try:
            value = int(raw)
        except ValueError:
            raise APIError(HTTPStatus.BAD_REQUEST,
                           f"query parameter '{name}' must be an integer") from None
        if value < minimum or (maximum is not None and value > maximum):
            bounds = f">= {minimum}" if maximum is None else f"between {minimum} and {maximum}"
            raise APIError(HTTPStatus.BAD_REQUEST,
                           f"query parameter '{name}' must be {bounds}")
        return value

    def json_body(self) -> Any:
        """Decode the body as JSON, or raise 400 if it is not valid JSON."""
        try:
            return json.loads(self.body)
        except ValueError:          # also covers bodies that are not UTF-8
            raise APIError(HTTPStatus.BAD_REQUEST, "the body is not valid JSON") from None


Response = tuple[HTTPStatus, dict[str, Any]]
Endpoint = Callable[[Request], Response]


@dataclass(frozen=True)
class Route:
    method: str
    pattern: re.Pattern[str]
    endpoint: Endpoint
    public: bool                    # True if no token is required


class Router:
    """Map an HTTP method and a path to an endpoint function.

    Path templates use ``{name}`` placeholders, for example
    ``/items/{item_id}``. The matched segments reach the endpoint in
    ``request.params``.
    """

    def __init__(self) -> None:
        self.routes: list[Route] = []

    def route(self, method: str, template: str, *,
              public: bool = False) -> Callable[[Endpoint], Endpoint]:
        """Decorator that registers an endpoint for ``method`` and ``template``."""
        pattern = re.compile("^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", template) + "$")

        def register(endpoint: Endpoint) -> Endpoint:
            self.routes.append(Route(method, pattern, endpoint, public))
            return endpoint

        return register

    def match(self, method: str, path: str) -> tuple[Route | None, dict[str, str], list[str]]:
        """Find the route for ``method`` and ``path``.

        Returns the route (or None), the captured path parameters and, when
        nothing matched, the methods that *are* allowed on ``path``.
        """
        allowed = []
        for route in self.routes:
            found = route.pattern.match(path)
            if found is None:
                continue
            if route.method == method:
                return route, found.groupdict(), []
            allowed.append(route.method)
        return None, {}, allowed


router = Router()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.route("GET", "/health", public=True)
def health(request: Request) -> Response:
    """Liveness probe for load balancers and container orchestrators."""
    return HTTPStatus.OK, {"status": "ok", "version": __version__}


@router.route("GET", "/api/v1/ensembles")
def list_ensembles(request: Request) -> Response:
    """List every ensemble with its number of realisations."""
    items = [{"id": name, "n_realizations": ensemble.n_realizations}
             for name, ensemble in request.store.ensembles.items()]
    return HTTPStatus.OK, {"items": items}


@router.route("GET", "/api/v1/ensembles/{ensemble}/vectors/{vector}")
def get_vector(request: Request) -> Response:
    """Return one vector of one ensemble, paginated by realisation."""
    name, vector = request.params["ensemble"], request.params["vector"]
    ensemble = request.store.ensembles.get(name)
    if ensemble is None:
        raise APIError(HTTPStatus.NOT_FOUND, f"ensemble '{name}' not found")
    if vector not in ensemble.vectors:
        raise APIError(HTTPStatus.NOT_FOUND,
                       f"vector '{vector}' not found in ensemble '{name}'")

    page = request.query_int("page", 1, minimum=1)
    page_size = request.query_int("page_size", DEFAULT_PAGE_SIZE,
                                  minimum=1, maximum=MAX_PAGE_SIZE)

    curves = ensemble.vectors[vector]
    total = len(curves)
    start = (page - 1) * page_size
    stop = min(start + page_size, total)
    return HTTPStatus.OK, {
        "ensemble": name,
        "vector": vector,
        "unit": request.store.unit,
        "dates": [d.isoformat() for d in request.store.dates],
        "realizations": [{"realization": j, "values": curves[j]}
                         for j in range(start, stop)],
        "page": page,
        "page_size": page_size,
        "total": total,
        "next_page": page + 1 if stop < total else None,
    }


@router.route("GET", "/api/v1/observations/{vector}")
def get_observations(request: Request) -> Response:
    """Return the observed values of a vector and their standard deviations."""
    vector = request.params["vector"]
    obs = request.store.observations.get(vector)
    if obs is None:
        raise APIError(HTTPStatus.NOT_FOUND, f"no observations for vector '{vector}'")
    return HTTPStatus.OK, {
        "vector": vector,
        "unit": request.store.unit,
        "dates": [d.isoformat() for d in obs.dates],
        "values": obs.values,
        "std": obs.std,
    }


@router.route("POST", "/api/v1/results")
def submit_result(request: Request) -> Response:
    """Accept an analysis result. The body must be a JSON object."""
    data = request.json_body()
    if not isinstance(data, dict):
        raise APIError(HTTPStatus.BAD_REQUEST, "the body must be a JSON object")
    return HTTPStatus.CREATED, {"status": "received", "fields": sorted(data)}


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


class EnsembleAPIHandler(BaseHTTPRequestHandler):
    """Turn each HTTP request into a call to the matching endpoint."""

    server: EnsembleAPIServer
    server_version = f"ReservoirEnsembleAPI/{__version__}"

    def version_string(self) -> str:
        """Value of the ``Server`` header (hides the Python version)."""
        return self.server_version

    def _dispatch(self) -> None:
        started = time.perf_counter()
        request_id = self.headers.get("X-Request-ID", "")
        if not _REQUEST_ID.fullmatch(request_id):
            request_id = uuid.uuid4().hex[:12]
        headers = {"X-Request-ID": request_id}

        try:
            status, payload = self._handle()
        except APIError as error:
            status, payload = error.status, {"error": error.message}
            headers.update(error.headers)
        except Exception:
            log.exception("[%s] unhandled error in %s %s", request_id, self.command, self.path)
            status, payload = HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal server error"}

        self._send_json(status, payload, headers)
        elapsed_ms = (time.perf_counter() - started) * 1000
        log.info("%s %s %s -> %d (%.1f ms) [%s]", self.client_address[0],
                 self.command, self.path, status, elapsed_ms, request_id)

    # http.server calls do_<METHOD>; send them all through one dispatcher so
    # unsupported methods get a JSON 405 instead of the default HTML 501.
    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _dispatch

    def _handle(self) -> Response:
        url = urlparse(self.path)
        path = "/" + "/".join(part for part in url.path.split("/") if part)

        route, params, allowed = router.match(self.command, path)
        if route is None or not route.public:
            self._authenticate()
        if route is None:
            if allowed:
                raise APIError(HTTPStatus.METHOD_NOT_ALLOWED,
                               f"method {self.command} is not allowed on {path}",
                               {"Allow": ", ".join(allowed)})
            raise APIError(HTTPStatus.NOT_FOUND, f"no endpoint {path}")

        return route.endpoint(Request(
            method=self.command,
            path=path,
            params=params,
            query=parse_qs(url.query),
            body=self._read_body(),
            store=self.server.store,
        ))

    def _authenticate(self) -> None:
        """Raise 401 unless the request carries ``Authorization: Bearer <token>``."""
        supplied = self.headers.get("Authorization", "").encode()
        expected = f"Bearer {self.server.token}".encode()
        if not hmac.compare_digest(supplied, expected):
            raise APIError(HTTPStatus.UNAUTHORIZED, "missing or invalid token",
                           {"WWW-Authenticate": 'Bearer realm="reservoir-ensemble-api"'})

    def _read_body(self) -> bytes:
        """Read the request body, enforcing a valid Content-Length and a size limit."""
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = -1
        if length < 0:
            raise APIError(HTTPStatus.BAD_REQUEST,
                           "the Content-Length header must be a non-negative integer")
        if length > MAX_BODY_BYTES:
            raise APIError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                           f"the body must not exceed {MAX_BODY_BYTES} bytes")
        return self.rfile.read(length)

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any],
                   headers: dict[str, str]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """Silence the default access log; ``_dispatch`` writes a richer one."""

    def log_message(self, format: str, *args: Any) -> None:
        """Send http.server's own messages (e.g. malformed requests) to logging."""
        log.warning("%s %s", self.address_string(), format % args)


class EnsembleAPIServer(ThreadingHTTPServer):
    """A threaded HTTP server that holds the access token and the data."""

    def __init__(self, address: tuple[str, int], *, token: str, store: DataStore) -> None:
        super().__init__(address, EnsembleAPIHandler)
        self.token = token
        self.store = store


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Reservoir Ensemble API.")
    parser.add_argument("--host", default=DEFAULT_HOST,
                        help=f"interface to listen on (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"port to listen on (default: {DEFAULT_PORT})")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s")
    token = os.environ.get("API_TOKEN", DEMO_TOKEN)
    server = EnsembleAPIServer((args.host, args.port), token=token, store=build_demo_store())

    log.info("Reservoir Ensemble API %s listening on http://%s:%d",
             __version__, args.host, server.server_port)
    if token == DEMO_TOKEN:
        log.info("Using the demo token '%s'; set API_TOKEN to choose your own", DEMO_TOKEN)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Shutting down")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
