"""Run from the project root with uvicorn beamrl.api.server:app."""

import json
import logging
import os
import threading
from contextlib import contextmanager
from time import monotonic
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from starlette.exceptions import HTTPException as StarletteError

from beamrl import registry
from beamrl.environments import BeamEnv
from beamrl.final.routes import ROUTES
from beamrl.paired import serving
from beamrl.registry.trace import Trace, frame
from beamrl.rl.settings import Route

VERSION = "1.0.0-rc.1"
PREFIX = "/api/v1"
routes = {r.id: r for r in ROUTES}
log = logging.getLogger("uvicorn.error")


def limit(key, default, cap):
    return max(1, min(int(os.getenv("BEAMRL_" + key, default)), cap))


STEPS = limit("STEPS", 400, 400)
SECONDS = limit("SECONDS", 8, 30)
BODY = limit("BODY", 16384, 65536)
slots = threading.BoundedSemaphore(limit("WORKERS", 2, 8))
origins = [
    o.strip()
    for o in os.getenv("BEAMRL_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if o.strip()
]
if "*" in origins:
    raise ValueError("CORS requires specific origins")


class Error(BaseModel):
    error: str


app = FastAPI(
    title="BeamRL",
    version=VERSION,
    responses={n: {"model": Error} for n in (404, 413, 422, 429, 503, 504)},
)


class SizeLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            body.extend(msg["body"])
            if len(body) > BODY:
                return await JSONResponse({"error": "body_limit"}, 413)(scope, receive, send)
            if not msg.get("more_body"):
                break

        async def buffered():
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, buffered, send)


app.add_middleware(SizeLimit)
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def audit(request: Request, call_next):
    start = monotonic()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("internal_error")
        response = JSONResponse({"error": "internal_error"}, 500)
    log.info(
        json.dumps(
            dict(
                route=getattr(request.scope.get("route"), "path", "unknown"),
                status=response.status_code,
                ms=round((monotonic() - start) * 1000, 2),
            )
        )
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(StarletteError)
async def http_error(request, exc):
    return JSONResponse({"error": exc.detail}, exc.status_code)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"error": "invalid_request"}, 422)


class Health(BaseModel):
    version: str = VERSION
    status: Literal["ok"] = "ok"
    max_steps: int = STEPS


class Policy(BaseModel):
    id: str
    name: str
    available: bool


class Benchmark(BaseModel):
    source: Literal["synthetic"]
    rows: list[dict[str, JsonValue]]
    trials: dict[str, list[dict[str, JsonValue]]]


class Recorded(BaseModel):
    source: Literal["recorded-counterfactual"]
    external: dict[str, dict[str, float | None]]
    followup: dict[str, dict[str, float | None]]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    scenario: str = Field(max_length=32)
    policy: str = Field(max_length=32)


class Simulation(Input):
    seed: int = Field(ge=0, lt=2**31)
    steps: int = Field(default=STEPS, ge=1, le=STEPS)


class Inference(Input):
    observation: list[Annotated[float, Field(ge=-1, le=1)]] = Field(min_length=218, max_length=218)


class Decision(BaseModel):
    action: int
    policy: str
    source: Literal["synthetic"] = "synthetic"


@contextmanager
def artifact(error="artifact_unavailable"):
    try:
        yield
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise HTTPException(503, error) from e


def index():
    with artifact():
        return json.loads((registry.ASSETS / "index.json").read_bytes())


def report(key):
    with artifact():
        spec = index()["report"]
        return json.loads(registry.checked(registry.ASSETS, "report.json", spec["sha256"]))[key]


@app.get(PREFIX + "/health")
def health() -> Health:
    return Health()


@app.get(PREFIX + "/scenarios")
def scenarios() -> list[Route]:
    return list(ROUTES)


@app.get(PREFIX + "/policies")
def policies() -> list[Policy]:
    return list(registry.catalogue())


@app.get(PREFIX + "/models")
def models() -> dict[str, JsonValue]:
    with artifact("model_unavailable"):
        return registry.metadata()


@app.get(PREFIX + "/artifacts")
def artifacts() -> dict[str, JsonValue]:
    return index()


@app.get(PREFIX + "/provenance")
def provenance() -> dict[str, JsonValue]:
    return report("provenance")


@app.get(PREFIX + "/benchmarks")
def benchmarks() -> Benchmark:
    return report("simulation")


@app.get(PREFIX + "/recorded")
def recorded() -> Recorded:
    return report("replay")


@app.get(PREFIX + "/training")
def training() -> dict[str, JsonValue]:
    return report("history")


@app.get(PREFIX + "/ablations")
def ablations() -> dict[str, JsonValue]:
    return report("ablations")


@app.get(PREFIX + "/traces")
def traces() -> list[dict[str, JsonValue]]:
    original = index()["traces"]
    if (registry.ASSETS.parent / "paired/index.json").is_file():
        return original + paired_index()["traces"]
    return original


@app.get(PREFIX + "/paired/artifacts")
def paired_index() -> dict[str, JsonValue]:
    with artifact():
        return json.loads((registry.ASSETS.parent / "paired/index.json").read_bytes())


@app.get(PREFIX + "/paired/models")
def paired_models() -> dict[str, JsonValue]:
    with artifact("model_unavailable"):
        return serving.metadata()


@app.get(PREFIX + "/paired")
def paired_report() -> dict[str, JsonValue]:
    with artifact():
        spec = paired_index()["report"]
        return json.loads(
            registry.checked(registry.ASSETS.parent / "paired", "report.json", spec["sha256"])
        )


@app.get(PREFIX + "/traces/{scenario}/{policy}")
def replay(scenario: str, policy: str) -> Trace:
    folder = registry.ASSETS
    if policy in serving.NAMES:
        folder = folder.parent / "paired"
        entries = paired_index()["traces"]
    else:
        entries = index()["traces"]
    for entry in entries:
        if (entry["scenario"], entry["policy"]) == (scenario, policy):
            with artifact():
                return Trace.model_validate_json(
                    registry.checked(folder, entry["file"], entry["sha256"])
                )
    raise HTTPException(404, "trace_not_registered")


@contextmanager
def admitted(req):
    if (
        req.scenario not in routes
        or req.policy not in registry.POLICY_NAMES
        or req.policy == "oracle"
    ):
        raise HTTPException(404, "unsupported_scenario_or_policy")
    if not slots.acquire(blocking=False):
        raise HTTPException(429, "capacity")
    try:
        expiry = monotonic() + SECONDS
        c = routes[req.scenario].config()
        with artifact("model_unavailable"):
            agent = registry.policy(req.policy, c)
        yield c, agent, expiry
        check_time(expiry)
    finally:
        slots.release()


def check_time(expiry):
    if monotonic() > expiry:
        raise HTTPException(504, "execution_limit")


@app.post(PREFIX + "/infer")
def infer(req: Inference) -> Decision:
    """Cold-start primitive action given one normalized synthetic-v1 observation."""
    with admitted(req) as (_, agent, _deadline):
        return Decision(
            policy=req.policy, action=int(agent(np.array(req.observation, np.float32), 0))
        )


@app.post(PREFIX + "/simulate")
def simulate(req: Simulation) -> Trace:
    """Run a fresh trajectory prefix. All diagnostic fields are post-action."""
    with admitted(req) as (c, agent, expiry):
        env = BeamEnv(c)
        obs, _ = env.reset(seed=req.seed)
        rows = []
        for t in range(req.steps):
            check_time(expiry)
            action = int(agent(obs, t))
            obs, _, end, cut, info = env.step(action)
            d = env.diagnostics()
            s = d.snapshot
            rows.append(
                frame(
                    dict(
                        x_m=float(d.pose.xy[0]),
                        y_m=float(d.pose.xy[1]),
                        action=action,
                        oracle_beam=s.oracle,
                        snr_db=float(s.snr_db[d.budget.beam]),
                        blockage_db=s.blockage_db,
                        effective_se=d.reward.effective_se,
                        throughput_mbps=d.reward.effective_se * c.radio.bandwidth_hz / 1e6,
                        **info,
                    )
                )
            )
            if end or cut:
                break
        return Trace(
            mode="computed",
            policy=req.policy,
            scenario=req.scenario,
            dt=c.dt_s,
            rsu=c.road.rsu_m,
            seed=req.seed,
            frames=rows,
        )
