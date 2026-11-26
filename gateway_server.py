#!/usr/bin/env python3
"""Binary tensor routing gateway and GPU worker. Linux little-endian, Python 3.11+.
Install: python3 -m pip install 'fastapi>=0.110,<1' 'uvicorn>=0.27,<1' 'httpx>=0.27,<1'
Start: set ROUTER_LIB, ROUTER_CLIENTS (JSON tenant -> bearer key), ROUTER_ADMIN_TOKEN,
then python3 gateway_server.py. Use one process per gateway; bind behind HTTPS for
public service. ROUTER_HOST defaults to 127.0.0.1, ROUTER_PORT to 8000. Set
ROUTER_DB to a persistent SQLite path. /v1/compute/usage reports the caller's totals.
Optional ROUTER_USD_PER_GB and ROUTER_USD_PER_MS default to 0 (meter-only).
ROUTER_SLOTS=1 sets concurrent native calls; size against available GPU memory.
ROUTER_INGRESS=8 limits concurrent uploads, routing and ledger commits.
Set it at least as high as the total dispatch slots you want busy in parallel.

POST /v1/compute/route
  Authorization: Bearer <client key>, Content-Type: application/octet-stream
  X-Tensor-Batch: B, X-Tensor-Dim: D (both nonnegative).
  X-Tensor-Keys: 1 if keys appended; X-Tensor-Deadlines: 1 if deadlines appended.
  Body (little-endian, no padding): float32[B,D], optional uint64[B], optional
  float32[B], in that order. Absent arrays become NULL. NaN/Inf in tensors pass
  to the library for per-item classification. Default limits: 16 MiB input,
  262144 rows, 1048576 columns. Zero-size axes supported.
  Binary response: int32[B] status, float32[B] route cost, float32[D] sink.
  0 ROUTED, 1 DROP_OBSTACLE, 2 DROP_UNREACHABLE, 3 DROP_LATE, 4 DROP_CORRUPT.
  Only ROUTED rows contribute to sink; all B rows retain their original indices.
  Route cost uses the library's units. X-Router-Native-Ms measures the C call.
  X-Router-Elapsed-Ms is server wall time through ledger commit, before transmission.
  X-Router-GB-Per-Ms = input tensor bytes / 1e9 / native ms.
  X-Router-Charge-Nanousd is USD * 1e9 rounded once per successful batch.
  Optional Idempotency-Key (1..128 printable identifier chars). A duplicate returns
  409, with the original X-Request-ID after commit; clients can retrieve their
  receipt via GET /v1/compute/usage/{id}. Response tensors are never persisted.

Example client:
  import struct, httpx
  data = struct.pack('<4f', 1., 2., 3., 4.)
  r = httpx.post('http://127.0.0.1:8000/v1/compute/route', content=data,
      headers={'Authorization':'Bearer '+key, 'Content-Type':'application/octet-stream',
               'X-Tensor-Batch':'2','X-Tensor-Dim':'2'})
  r.raise_for_status()
  status0, status1, cost0, cost1, sink0, sink1 = struct.unpack('<2i2f2f', r.content)

Workers use the same file with ROUTER_ROLE=worker, ROUTER_NODE, ROUTER_WORKER_TOKEN,
ROUTER_REQUIRE_CUDA=1. The controller deploys these automatically inside the
rented container and registers its local SSH-forwarded port. Single gateway and
single orchestrator run on the same stable host and share its loopback network.
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes as C
import hashlib
import hmac
import json
import os
import re
import sqlite3
import sys
import time
import uuid
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import httpx
import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPBearer
from flow_router import FlowRouter
from starlette.requests import ClientDisconnect

MIME = "application/octet-stream"
MAX_BODY, MAX_BATCH, MAX_DIM = 16 << 20, 262144, 1048576
STATUSES = ("routed", "drop-obstacle", "drop-unreachable", "drop-late", "drop-corrupt")
PF, PU, PI = C.POINTER(C.c_float), C.POINTER(C.c_uint64), C.POINTER(C.c_int32)
TOKEN = re.compile(r"[!-~]{16,512}", re.ASCII)
NODE = re.compile(r"[a-z0-9-]{1,80}", re.ASCII)


class Fault(Exception):
    def __init__(self, status, message, code, headers=None):
        self.status, self.message, self.code = status, message, code
        self.headers = headers or {}


def denied():
    return Fault(401, "Invalid bearer credential", "invalid_api_key",
                 {"WWW-Authenticate": "Bearer"})


def secret(value):
    if not isinstance(value, str) or not TOKEN.fullmatch(value):
        raise ValueError("Bearer credentials must contain 16..512 visible ASCII characters")
    return value


def bearer(request):
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not TOKEN.fullmatch(value):
        raise denied()
    return value


def authorize(request, expected):
    if not hmac.compare_digest(bearer(request), expected):
        raise denied()


def number(value, limit, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,18}", value):
        raise Fault(400, f"Invalid {name}", "invalid_header")
    result = int(value)
    if result > limit:
        raise Fault(413, f"{name} exceeds configured limit", "batch_too_large")
    return result


@dataclass(frozen=True)
class Shape:
    batch: int
    dim: int
    keys: int
    deadlines: int

    @classmethod
    def parse(cls, h):
        if h.get("content-type", "").partition(";")[0].strip().lower() != MIME:
            raise Fault(415, "Use application/octet-stream", "invalid_content_type")
        if h.get("content-encoding", "identity").lower() != "identity":
            raise Fault(415, "Unsupported content encoding", "invalid_content_encoding")
        s = cls(number(h.get("x-tensor-batch"), MAX_BATCH, "batch"),
                number(h.get("x-tensor-dim"), MAX_DIM, "dim"),
                number(h.get("x-tensor-keys", "0"), 1, "keys"),
                number(h.get("x-tensor-deadlines", "0"), 1, "deadlines"))
        if s.size > MAX_BODY:
            raise Fault(413, "Input exceeds 16 MiB", "batch_too_large")
        if "content-length" in h and number(h["content-length"], MAX_BODY, "length") != s.size:
            raise Fault(400, "Body length does not match shape", "invalid_length")
        return s

    @property
    def tensor_bytes(self):
        return self.batch * self.dim * 4

    @property
    def size(self):
        return self.tensor_bytes + self.batch * (self.keys * 8 + self.deadlines * 4)

    @property
    def output_size(self):
        return 8 * self.batch + 4 * self.dim

    def headers(self):
        return dict(zip(("X-Tensor-Batch","X-Tensor-Dim","X-Tensor-Keys","X-Tensor-Deadlines"),
                        map(str, (self.batch, self.dim, self.keys, self.deadlines))))


async def read_batch(request, shape):
    data = bytearray()
    try:
        async with asyncio.timeout(30):
            async for chunk in request.stream():
                if len(data) + len(chunk) > shape.size:
                    raise Fault(400, "Unexpected trailing bytes", "invalid_length")
                data.extend(chunk)
    except TimeoutError:
        raise Fault(408, "Upload exceeded 30 seconds", "upload_timeout") from None
    except ClientDisconnect:
        raise Fault(400, "Client disconnected during upload", "incomplete_upload") from None
    if len(data) != shape.size:
        raise Fault(400, "Truncated batch", "invalid_length")
    return data


@dataclass
class Result:
    data: bytes
    counts: tuple
    native_ns: int


class Native:
    """Binding for tensor_router.h. Each call exclusively owns all writable buffers."""
    def __init__(self, path, require_cuda):
        if sys.byteorder != "little" or C.sizeof(C.c_float) != 4:
            raise RuntimeError("This binary wire implementation requires little-endian float32")
        path = Path(path).resolve(strict=True)
        with path.open("rb") as src:
            self.sha = hashlib.file_digest(src, "sha256").hexdigest()
        self.lib = C.CDLL(str(path))
        info, version = self.lib.route_tensor_info, self.lib.route_tensor_version
        info.argtypes = [C.POINTER(C.c_int64), C.POINTER(C.c_int64), PI]
        info.restype = None
        version.argtypes, version.restype = [], C.c_char_p
        self.call = self.lib.route_tensor_batch
        self.call.argtypes = [PF, C.c_int64, C.c_int64, PU, PF, PI, PF, PF]
        self.call.restype = C.c_int64
        slots, routable, backend = C.c_int64(), C.c_int64(), C.c_int32()
        info(C.byref(slots), C.byref(routable), C.byref(backend))
        self.backend = backend.value
        self.info = dict(table_slots=slots.value, routable_slots=routable.value,
                         backend=self.backend, version=(version() or b"").decode("utf8", "replace"),
                         sha256=self.sha)
        if self.backend not in (0, 1) or (require_cuda and self.backend != 1):
            raise RuntimeError("Requested CUDA backend is unavailable or backend ID is invalid")

    def run(self, s, data):
        # Zero rows still require a valid status pointer; nonzero dim needs a tensor pointer.
        tensors = ((C.c_float * (s.batch * s.dim)).from_buffer(data) if s.tensor_bytes
                   else (C.c_float * 1)() if s.dim else None)
        pos = s.tensor_bytes
        keys = None
        if s.keys:
            key_type = C.c_uint64 * s.batch
            keys = (key_type.from_buffer_copy(data, pos) if pos % C.alignment(C.c_uint64)
                    else key_type.from_buffer(data, pos))
            pos += 8 * s.batch
        deadlines = (C.c_float * s.batch).from_buffer(data, pos) if s.deadlines else None
        # One aligned output blob, with no per-row Python objects on the wire.
        output = bytearray(s.output_size)
        status = (C.c_int32 * s.batch).from_buffer(output) if s.batch else (C.c_int32 * 1)()
        latency = (C.c_float * s.batch).from_buffer(output, 4*s.batch) if s.batch else None
        sink = (C.c_float * s.dim).from_buffer(output, 8*s.batch) if s.dim else None
        start = time.perf_counter_ns()
        routed = self.call(tensors, s.batch, s.dim, keys, deadlines, status, latency, sink)
        elapsed = max(1, time.perf_counter_ns() - start)
        if routed < 0:
            if routed == -2:
                raise Fault(503, "Native backend unavailable", "backend_unavailable")
            raise Fault(502, "Native library rejected validated arguments", "native_error")
        counts = [0] * len(STATUSES)
        for code in memoryview(output)[:4*s.batch].cast("i"):
            if not 0 <= code < len(counts):
                raise Fault(502, "Unknown native status", "invalid_native_result")
            counts[code] += 1
        if routed != counts[0]:
            raise Fault(502, "Inconsistent native routed count", "invalid_native_result")
        return Result(bytes(output), tuple(counts), elapsed)


def rate(name):
    value = Decimal(os.getenv(name, "0"))
    if not value.is_finite() or not 0 <= value <= 1000:
        raise ValueError(f"{name} must be a finite USD rate between 0 and 1000")
    return value


class Ledger:
    def __init__(self):
        self.path = os.getenv("ROUTER_DB", "router-usage.sqlite3")
        self.gb_rate, self.ms_rate = rate("ROUTER_USD_PER_GB"), rate("ROUTER_USD_PER_MS")
        with closing(self.db()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS usage(
                id TEXT PRIMARY KEY, tenant TEXT NOT NULL, idem TEXT, node TEXT NOT NULL,
                bytes INTEGER NOT NULL, native_ns INTEGER NOT NULL, nanousd INTEGER NOT NULL,
                created_unix INTEGER NOT NULL, UNIQUE(tenant,idem))""")
            db.commit()

    def db(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def previous(self, tenant, idem):
        with closing(self.db()) as db:
            row = db.execute("SELECT id FROM usage WHERE tenant=? AND idem=?", (tenant, idem)).fetchone()
            return row["id"] if row else None

    def record(self, rid, tenant, idem, node, size, ns):
        charge = int((size*self.gb_rate + ns*1000*self.ms_rate).to_integral_value(rounding=ROUND_HALF_UP))
        with closing(self.db()) as db, db:
            db.execute("INSERT INTO usage VALUES(?,?,?,?,?,?,?,?)",
                       (rid, tenant, idem, node, size, ns, charge, int(time.time())))
        return charge

    def report(self, tenant, rid=None):
        with closing(self.db()) as db:
            if rid is None:
                row = db.execute("""SELECT count(*) AS requests, coalesce(sum(bytes),0) AS bytes,
                      coalesce(sum(native_ns),0) AS native_ns, coalesce(sum(nanousd),0) AS nanousd
                      FROM usage WHERE tenant=?""", (tenant,)).fetchone()
            else:
                row = db.execute("""SELECT id,node,bytes,native_ns,nanousd,created_unix
                                   FROM usage WHERE tenant=? AND id=?""", (tenant,rid)).fetchone()
            if row is None:
                raise Fault(404, "Receipt does not exist", "not_found")
            return dict(row)


@dataclass
class Node:
    name: str
    slots: int
    port: int = 0
    token: str = ""
    until: float = float("inf")
    busy: int = 0
    last_pick: int = 0


class Pool:
    """All state changes run on the single ASGI event loop."""
    def __init__(self, slots):
        self.nodes = {"local": Node("local", slots)}
        self.last = time.monotonic()
        self.busy_s = self.capacity_s = 0.
        self.serial = 0
        self.epoch = uuid.uuid4().hex
        self.flow = FlowRouter()

    def advance(self):
        now = time.monotonic()
        for n in self.nodes.copy().values():
            dt = max(0., min(now, n.until) - self.last)
            elapsed = now - self.last
            self.busy_s += n.busy * elapsed
            # A draining slot still contributes capacity until its job completes.
            self.capacity_s += n.slots * dt + n.busy * (elapsed - dt)
            if n.until <= now and not n.busy:
                del self.nodes[n.name]
        self.last = now
        return now

    def reserve(self):
        now = self.advance()
        avail = [n for n in self.nodes.values() if n.until > now and n.busy < n.slots]
        if not avail:
            raise Fault(429, "All routing slots are busy", "overloaded", {"Retry-After":"1"})
        n = self.flow.pick(avail, now)
        self.serial += 1
        n.last_pick, n.busy = self.serial, n.busy + 1
        return n

    def release(self, node):
        self.advance()
        node.busy -= 1


def make_app():
    role = os.getenv("ROUTER_ROLE", "gateway")
    if role not in {"gateway", "worker"}:
        raise ValueError("Unknown ROUTER_ROLE")
    edge = role == "gateway"
    slots = int(os.getenv("ROUTER_SLOTS", "1"))
    ingress = int(os.getenv("ROUTER_INGRESS", "8"))
    if not 1 <= slots <= ingress <= 256:
        raise ValueError("Require 1 <= ROUTER_SLOTS <= ROUTER_INGRESS <= 256")
    admin = secret(os.environ["ROUTER_ADMIN_TOKEN" if edge else "ROUTER_WORKER_TOKEN"])
    clients = json.loads(os.environ["ROUTER_CLIENTS"]) if edge else {}
    if edge and (not isinstance(clients, dict) or not clients or
                 len(set(clients.values())) != len(clients) or admin in clients.values()):
        raise ValueError("Use distinct client and admin credentials")
    for value in clients.values():
        secret(value)
    node_id = "local" if edge else os.environ["ROUTER_NODE"]
    if not NODE.fullmatch(node_id):
        raise ValueError("Invalid ROUTER_NODE")
    pool, active_keys, jobs = Pool(slots), set(), set()
    admitted = 0

    @asynccontextmanager
    async def lifespan(app):
        app.state.native = Native(os.getenv("ROUTER_LIB", "./libtensor_router.so"),
                                  os.getenv("ROUTER_REQUIRE_CUDA", "0") == "1")
        app.state.ledger = Ledger() if edge else None
        async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
            app.state.http = client
            yield
            if jobs:
                await asyncio.gather(*list(jobs), return_exceptions=True)

    app = FastAPI(title="Tensor Router", version="1", lifespan=lifespan,
                  dependencies=[Depends(HTTPBearer(auto_error=False))])

    @app.exception_handler(Fault)
    async def failure(request, exc):
        kind = "server_error" if exc.status >= 500 else "invalid_request_error"
        return JSONResponse({"error":{"message":exc.message,"type":kind,"code":exc.code,"param":None}},
                            status_code=exc.status, headers=exc.headers)

    def tenant(request):
        value = bearer(request)
        for name, key in clients.items():
            if hmac.compare_digest(value, key):
                return name
        raise denied()

    @app.get("/internal/health")
    async def health(request: Request):
        authorize(request, admin)
        return dict(node=node_id, slots=slots, busy=pool.nodes["local"].busy, **app.state.native.info)

    async def forward(n, s, data):
        headers = {**s.headers(), "Content-Type":MIME, "Authorization":"Bearer "+n.token,
                   "Content-Length":str(s.size)}
        async def chunks():
            if data:
                yield memoryview(data)
        sent = time.perf_counter_ns()
        try:
            async with app.state.http.stream("POST", f"http://127.0.0.1:{n.port}/internal/route",
                                             headers=headers, content=chunks()) as res:
                if res.status_code == 429:
                    raise Fault(429, "Worker busy", "overloaded", {"Retry-After":"1"})
                res.raise_for_status()
                h = res.headers
                counts = tuple(int(h["x-router-"+k]) for k in STATUSES)
                ns = int(h["x-router-native-ns"])
                if (min(counts) < 0 or sum(counts) != s.batch or ns < 1
                    or ns > time.perf_counter_ns()-sent+1_000_000
                    or int(h["content-length"]) != s.output_size or h["x-router-node"] != n.name
                    or h.get("content-encoding", "identity") != "identity"):
                    raise ValueError("Invalid worker result")
                out = bytearray()
                async for chunk in res.aiter_raw():
                    if len(out)+len(chunk) > s.output_size:
                        raise ValueError("Oversize worker output")
                    out.extend(chunk)
                if len(out) != s.output_size:
                    raise ValueError("Incomplete worker result")
                return Result(bytes(out), counts, ns)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            pool.advance()
            n.until = 0  # Re-enabled only after the controller's next readiness check.
            raise Fault(502, "Spot worker unavailable", "worker_unavailable") from exc

    async def process(request, customer, idem, rid, started):
        s = Shape.parse(request.headers)
        data = await read_batch(request, s)
        n = pool.reserve()
        try:
            if n.port:
                result = await forward(n, s, data)
            else:
                result = await asyncio.to_thread(app.state.native.run, s, data)
            pool.flow.record_success(n.name, result.native_ns, result.counts)
        except Exception:
            pool.flow.record_error(n.name)
            raise
        finally:
            pool.release(n)
        h = {"X-Request-ID":rid, "X-Router-Node":node_id if not edge else n.name,
             "X-Tensor-Batch":str(s.batch), "X-Tensor-Dim":str(s.dim),
             "X-Router-Input-Bytes":str(s.tensor_bytes), "X-Router-Native-Ns":str(result.native_ns),
             "X-Router-Native-Ms":f"{result.native_ns/1e6:.6f}",
             "X-Router-GB-Per-Ms":f"{s.tensor_bytes/(1000*result.native_ns):.12g}",
             **{"X-Router-"+k:str(v) for k,v in zip(STATUSES,result.counts)}}
        if edge:
            try:
                charge = await asyncio.to_thread(app.state.ledger.record, rid, customer, idem,
                                                n.name, s.tensor_bytes, result.native_ns)
            except sqlite3.Error as exc:
                raise Fault(503, "Cannot commit usage receipt", "ledger_unavailable") from exc
            h["X-Router-Charge-Nanousd"] = str(charge)
        h["X-Router-Elapsed-Ms"] = f"{(time.perf_counter_ns()-started)/1e6:.6f}"
        return Response(result.data, media_type=MIME, headers=h)

    async def handle(request: Request):
        nonlocal admitted
        started = time.perf_counter_ns()
        customer = tenant(request) if edge else None
        if not edge:
            authorize(request, admin)
        idem = request.headers.get("idempotency-key") if edge else None
        if idem is not None and not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", idem):
            raise Fault(400, "Invalid Idempotency-Key", "invalid_key")
        key = (customer, idem)
        if idem and key in active_keys:
            raise Fault(409, "Request in progress", "in_progress")
        if admitted >= ingress:
            raise Fault(429, "Ingress at capacity", "overloaded", {"Retry-After":"1"})
        admitted += 1
        if idem:
            active_keys.add(key)

        async def work():
            nonlocal admitted
            try:
                if idem:
                    prev = await asyncio.to_thread(app.state.ledger.previous, customer, idem)
                    if prev:
                        raise Fault(409, "Request already billed", "already_billed", {"X-Request-ID":prev})
                return await process(request, customer, idem, uuid.uuid4().hex, started)
            finally:
                active_keys.discard(key)
                admitted -= 1

        task = asyncio.create_task(work())
        jobs.add(task)
        def finished(future):
            jobs.discard(future)
            if not future.cancelled():
                future.exception()  # A disconnected caller can leave a completed job behind.
        task.add_done_callback(finished)
        return await asyncio.shield(task)

    binary = {MIME: {"schema": {"type": "string", "format": "binary"}}}
    app.add_api_route(
        "/v1/compute/route" if edge else "/internal/route", handle, methods=["POST"],
        response_class=Response, summary="Route a row-major float32 tensor batch",
        responses={200: {"description": "int32 statuses, float32 route costs, float32 sink", "content": binary}},
        openapi_extra={
            "requestBody": {"required": True, "content": binary},
            "parameters": [
                {"name": name, "in": "header", "required": required,
                 "schema": {"type": "integer", "minimum": 0, "maximum": maximum}}
                for name, required, maximum in [
                    ("X-Tensor-Batch", True, MAX_BATCH), ("X-Tensor-Dim", True, MAX_DIM),
                    ("X-Tensor-Keys", False, 1), ("X-Tensor-Deadlines", False, 1)]
            ]})
    if edge:
        @app.get("/v1/compute/usage")
        async def usage(request: Request):
            return await asyncio.to_thread(app.state.ledger.report, tenant(request))

        @app.get("/v1/compute/usage/{rid}")
        async def receipt(rid: str, request: Request):
            return await asyncio.to_thread(app.state.ledger.report, tenant(request), rid)

        @app.get("/internal/metrics")
        async def metrics(request: Request):
            authorize(request, admin)
            pool.advance()
            return dict(epoch=pool.epoch, busy_seconds=pool.busy_s, capacity_seconds=pool.capacity_s,
                        sha256=app.state.native.sha, registered=len(pool.nodes)-1, flow=pool.flow.snapshot())

        @app.api_route("/internal/workers/{name}", methods=["PUT","DELETE"], include_in_schema=False)
        async def member(name: str, request: Request):
            authorize(request, admin)
            if not NODE.fullmatch(name) or name == "local":
                raise Fault(400, "Invalid node ID", "invalid_node")
            pool.advance()
            n = pool.nodes.get(name)
            if request.method == "DELETE":
                if n:
                    n.until = 0
                return {"busy":n.busy if n else 0}
            try:
                entry = await request.json()
                port, count, ttl = entry["port"], entry["slots"], entry["ttl"]
                token = secret(entry["token"])
            except (KeyError, TypeError, ValueError):
                raise Fault(400, "Invalid worker registration", "invalid_worker") from None
            if not (type(port) is int and 1024 <= port <= 65535 and type(count) is int
                    and 1 <= count <= 256 and type(ttl) is int and 5 <= ttl <= 3600):
                raise Fault(400, "Invalid worker capacity/port/lease", "invalid_worker")
            if n and n.busy and (port, count, token) != (n.port,n.slots,n.token):
                raise Fault(409, "Drain worker before reconfiguration", "busy")
            n = n or Node(name,count)
            n.port, n.slots, n.token, n.until = port, count, token, time.monotonic()+ttl
            pool.nodes[name] = n
            return {"registered":name}
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    os.umask(0o077)
    uvicorn.run(make_app(), host=os.getenv("ROUTER_HOST","127.0.0.1"),
                port=int(os.getenv("ROUTER_PORT","8000")), workers=1,
                limit_concurrency=int(os.getenv("ROUTER_INGRESS","8"))+32)
