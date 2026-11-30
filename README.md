# Reservoir Ensemble API

A REST API that serves reservoir-simulation forecasts (ensembles of
production-rate time series) together with field observations. It comes with a
Python client that pages through the API, cleans the data and quantifies the
forecast uncertainty.

The server uses only the Python standard library. That keeps the HTTP mechanics
that frameworks usually hide in plain sight: routing, authentication,
pagination, status codes and error handling.

![Prior and posterior production forecasts with observations](docs/fan_chart.png)

*Prior and posterior forecasts (P90 to P10 band and P50) against the observed
rates. The client in `src/ensemble_pipeline.py` draws this from data fetched
through the API.*

## Highlights

- **REST design.** Versioned resource URLs, bearer-token authentication,
  pagination with a `next_page` pointer, and JSON error bodies with the correct
  status codes (400, 401, 404, 405, 413, 500).
- **Built to be operated.** A `/health` endpoint for liveness probes, an access
  log with the latency of every request, `X-Request-ID` tracing, and
  configuration through command-line flags and environment variables.
- **Tested.** Integration tests start a real server on a free port and cover
  every endpoint and error path. Unit tests check the analysis against hand
  calculations.
- **End-to-end client.** Downloads every page, drops failed realisations,
  computes P90/P50/P10 and a data-misfit score, and draws a fan chart.
- **No dependencies for the server.** Python 3.10 or newer is all it needs.

## Project structure

```
.
├── src/
│   ├── ensemble_api_server.py        # the REST API (standard library only)
│   └── ensemble_pipeline.py          # client: download, clean, analyse, plot
├── tests/
│   ├── test_ensemble_api_server.py   # HTTP integration tests
│   └── test_ensemble_pipeline.py     # unit tests for the analysis
├── tutorial/
│   └── notebook.ipynb                # first requests to the API, step by step
├── docs/
│   └── fan_chart.png
├── pyproject.toml                    # pytest and ruff settings
└── requirements.txt
```

## Quick start

```bash
git clone https://github.com/mikeljordan/reservoir-ensemble-api.git
cd reservoir-ensemble-api
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Start the API and leave this terminal open
python src/ensemble_api_server.py

# 2. In a second terminal, run the client
python src/ensemble_pipeline.py

# 3. Run the tests (they start their own server)
python -m pytest
```

The client prints summary statistics for each ensemble and saves `fan_chart.pdf`:

```text
prior: 49 realisations used, removed [17]
               P90     P50     P10    mean
date
2024-01-01  3760.9  5255.5  6833.8  5163.6
2026-12-01   532.7  1007.7  1731.9  1098.2
normalised misfit J/m: median 21.86, min 1.19, max 310.13

posterior: 50 realisations used, removed []
               P90     P50     P10    mean
date
2024-01-01  4508.1  4931.6  5278.7  4920.9
2026-12-01   711.3   838.4   976.8   838.6
normalised misfit J/m: median 1.44, min 0.29, max 16.65
```

The posterior is far narrower than the prior, and its median misfit is close
to 1. That means its realisations match the observations to within the
measurement error.

## API reference

Every endpoint under `/api/v1` needs the header
`Authorization: Bearer <token>`. The demo token is `practice-token`.

| Method | Path                                            | Description                               |
|--------|-------------------------------------------------|-------------------------------------------|
| GET    | `/health`                                       | Liveness probe (no token needed)          |
| GET    | `/api/v1/ensembles`                             | List the ensembles                        |
| GET    | `/api/v1/ensembles/{ensemble}/vectors/{vector}` | One vector, paginated by realisation      |
| GET    | `/api/v1/observations/{vector}`                 | Observed values and standard deviations   |
| POST   | `/api/v1/results`                               | Submit an analysis result (a JSON object) |

### Example: one page of realisations

```bash
curl -H "Authorization: Bearer practice-token" \
     "http://127.0.0.1:8000/api/v1/ensembles/posterior/vectors/FOPR?page=1&page_size=2"
```

```json
{
  "ensemble": "posterior",
  "vector": "FOPR",
  "unit": "Sm3/day",
  "dates": ["2024-01-01", "2024-02-01", "2024-03-01"],
  "realizations": [
    {"realization": 0, "values": [5753.0, 5454.8, 5189.8]},
    {"realization": 1, "values": [5119.9, 4868.7, 4644.9]}
  ],
  "page": 1,
  "page_size": 2,
  "total": 50,
  "next_page": 2
}
```

*The real response has 36 entries in `dates` and in each `values` array; they
are shortened here.*

| Query parameter | Default | Allowed values |
|-----------------|---------|----------------|
| `page`          | 1       | 1 or more      |
| `page_size`     | 20      | 1 to 100       |

To fetch everything, follow `next_page` until it is `null`:

```python
import requests

session = requests.Session()
session.headers["Authorization"] = "Bearer practice-token"
url = "http://127.0.0.1:8000/api/v1/ensembles/prior/vectors/FOPR"

realizations, page = [], 1
while page is not None:
    response = session.get(url, params={"page": page, "page_size": 20}, timeout=30)
    response.raise_for_status()
    body = response.json()
    realizations += body["realizations"]
    page = body["next_page"]
```

A missing value inside a realisation is sent as `null`.

### Errors

Every error has the body `{"error": "<message>"}`.

| Status | When                                                                      |
|--------|---------------------------------------------------------------------------|
| 400    | Invalid query parameter, malformed JSON, or a body that is not an object   |
| 401    | Missing or wrong token (the response includes `WWW-Authenticate: Bearer`)  |
| 404    | Unknown ensemble, vector or path                                          |
| 405    | Method not allowed on that path (the `Allow` header lists the valid ones) |
| 413    | Request body larger than 1 MB                                             |
| 500    | Unexpected server error (logged with its request ID)                      |

### Tracing and logs

Every response carries an `X-Request-ID` header. The server echoes the ID the
client sends, or generates one. The same ID appears in the access log, so a
failing request can be found quickly:

```text
2026-11-30 08:12:21,417 INFO    127.0.0.1 GET /api/v1/ensembles -> 200 (0.1 ms) [5e01ac6682a5]
```

## Configuration

| Setting              | How to set it                           | Default                        |
|----------------------|-----------------------------------------|--------------------------------|
| Host                 | `--host`                                | `127.0.0.1`                    |
| Port                 | `--port`                                | `8000`                         |
| Access token         | `API_TOKEN` (read by server and client) | `practice-token`               |
| Client's API address | `API_BASE_URL`                          | `http://127.0.0.1:8000/api/v1` |

```bash
API_TOKEN=my-secret python src/ensemble_api_server.py --port 8080
API_TOKEN=my-secret API_BASE_URL=http://127.0.0.1:8080/api/v1 python src/ensemble_pipeline.py
```

## The data

The data is synthetic. It is generated at start-up from fixed random seeds, so
every run serves the same numbers.

- **Time axis:** 36 monthly report dates starting January 2024.
- **Vector:** `FOPR`, the field oil production rate in Sm³/day.
- **Realisations:** each one is an exponential decline curve
  q(t) = q₀ · exp(−t / τ), with q₀ and τ drawn from log-normal distributions.
  - `prior`: wide uncertainty, the forecast before history matching.
  - `posterior`: narrow uncertainty centred near the truth, the forecast after
    history matching.
- **Observations:** the true curve plus 3 % noise, every third month for two years.
- **A failed run:** realisation 17 of the prior has no values for its last six
  dates, so clients have to handle gaps in the data.

**P90/P50/P10.** These follow the industry convention: P90 is the value
exceeded with 90 % probability, which is the 10th percentile.

**Misfit.** The data misfit of realisation *j* is
J<sub>j</sub> = Σ<sub>i</sub> ((d<sub>i</sub> − y<sub>ij</sub>) / σ<sub>i</sub>)²,
where d<sub>i</sub> is an observation, σ<sub>i</sub> its standard deviation and
y<sub>ij</sub> the simulated value. Dividing by the number of observations
*m* gives J/m ≈ 1 for a realisation that fits within the measurement error.

## Design notes

**Why the standard library?** Writing the router, authentication check and
error handling by hand makes every HTTP decision visible in about 300 lines.
Examples are when to answer 401, 404 or 405, how pagination is signalled, and
what a client sees when something breaks.

**What would change in production.**

- A web framework with request validation and generated OpenAPI documentation,
  such as FastAPI.
- Short-lived OAuth 2.0 tokens from an identity provider instead of a static token.
- A database or time-series store instead of in-memory data.
- HTTPS through a reverse proxy.
- Structured JSON logs and metrics for monitoring.
- A container image with CI that runs the tests on every push.

---

All data and credentials in this repository are synthetic and for
demonstration only.
