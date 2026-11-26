#!/usr/bin/env python3
"""Vast.ai interruptible GPU controller. Linux, Python 3.11+, OpenSSH, httpx.
Run on the gateway host. Keep SPOT_STATE on a durable local filesystem.
  export VAST_API_KEY=... ROUTER_ADMIN_TOKEN=...
  export ROUTER_LIB=/absolute/path/libtensor_router.so
  export SPOT_SSH_KEY=/absolute/path/to/private_key    # register its public key at Vast
  export SPOT_IMAGE='your-registry/your-cuda-python-image:your-tag'
  export SPOT_MAX_USD_HOUR=0.45 SPOT_MAX_NODES=3     # example ceilings
  python3 spot_orchestrator.py --offers              # read-only offer lookup
  python3 spot_orchestrator.py --once                # read-only load + market snapshot
  python3 spot_orchestrator.py --apply               # continuous paid autoscaling
  python3 spot_orchestrator.py --apply --drain       # drain and destroy owned leases
The gateway must run as one process on loopback at ROUTER_GATEWAY (default
http://127.0.0.1:8000), with the same .so. gateway_server.py must be adjacent
or selected by SPOT_GATEWAY_FILE. The Docker image must support Vast ssh_direct
and the library's CPU/CUDA ABI, with python3 >=3.11, venv/pip, tar, flock and
a writable /opt. Preinstall FastAPI, Uvicorn and httpx or allow pip to install
them inside the instance. The orchestrator uploads only the .so, gateway file
and that worker's credential. No inbound worker HTTP port is published.
Each new instance pins its SSH key on first use (TOFU). Set SPOT_HOSTKEY_POLICY=yes
and preseed SPOT_STATE/known_hosts for installations requiring preverified keys.

Load = integral of occupied dispatch slots / integral of available slots between
samples; local + healthy rented capacity. >70% for SPOT_HIGH_SECONDS (default
20) adds one node; <30% for SPOT_LOW_SECONDS (180) drains one. SPOT_POLL=10s,
SPOT_COOLDOWN=60s, SPOT_BOOT_TIMEOUT=600s, SPOT_DRAIN_TIMEOUT=180s (forced
release of unresponsive/stuck jobs after this bound), SPOT_DISK_GB=16.
SPOT_MIN_GPU_MB=8192, optional SPOT_GPU_NAME, SPOT_MIN_CUDA, SPOT_MIN_CC
(compute capability x100). One NVIDIA GPU per lease. The price cap compares
the bid and quoted hourly total including the requested disk; variable network
usage and changing provider prices are separate. No global market comparison.
Order intents and instance IDs survive restart. One controller per state dir.
If create times out, a unique label recovers the contract automatically once
visible. A still-unresolved intent blocks new orders; after checking provider
history, --apply --forget-unconfirmed LABEL releases that specific intent.
Keep the controller running for health checks, lease renewal, and scale-down.
Stopping the controller alone leaves purchased instances rented.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import io
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import secrets
import shlex
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
import uuid

import httpx

LOG = logging.getLogger("tensor.spot")
API = "https://console.vast.ai"
REMOTE = "/opt/tensor-router"
REMOTE_PORT = 18081
REQUIREMENTS = ["fastapi>=0.110,<1", "uvicorn>=0.27,<1", "httpx>=0.27,<1"]


def numeric(name, default, low, high, cast=int):
    value = cast(os.getenv(name, str(default)))
    if not low <= value <= high:
        raise ValueError(f"{name} must be within [{low}, {high}]")
    return value


class Settings:
    def __init__(self, live):
        self.api_key = os.environ["VAST_API_KEY"]
        self.max_price = numeric("SPOT_MAX_USD_HOUR", 0.5, 0.000001, 10000, float)
        self.max_nodes = numeric("SPOT_MAX_NODES", 3, 1, 32)
        self.disk = numeric("SPOT_DISK_GB", 16, 1, 4096)
        self.poll = numeric("SPOT_POLL", 10, 2, 120)
        self.high = numeric("SPOT_HIGH_SECONDS", 20, 0, 86400)
        self.low = numeric("SPOT_LOW_SECONDS", 180, 0, 86400)
        self.cooldown = numeric("SPOT_COOLDOWN", 60, 0, 86400)
        self.boot_timeout = numeric("SPOT_BOOT_TIMEOUT", 600, 30, 86400)
        self.drain_timeout = numeric("SPOT_DRAIN_TIMEOUT", 180, 10, 86400)
        self.ttl = max(60, self.poll*6)
        self.root = Path(os.getenv("SPOT_STATE","./router-fleet")).resolve()
        self.gateway = os.getenv("ROUTER_GATEWAY","http://127.0.0.1:8000").rstrip("/")
        address = httpx.URL(self.gateway)
        if address.scheme != "http" or address.host not in {"localhost","127.0.0.1","::1"}:
            raise ValueError("ROUTER_GATEWAY must point at the local gateway")
        self.admin = os.getenv("ROUTER_ADMIN_TOKEN","")
        self.image = os.getenv("SPOT_IMAGE","")
        self.lib = Path(os.getenv("ROUTER_LIB","./libtensor_router.so")).resolve()
        self.script = Path(os.getenv("SPOT_GATEWAY_FILE",str(Path(__file__).with_name("gateway_server.py")))).resolve()
        self.key = Path(os.getenv("SPOT_SSH_KEY","~/.ssh/id_ed25519")).expanduser().resolve()
        self.hostkey = os.getenv("SPOT_HOSTKEY_POLICY","accept-new")
        if self.hostkey not in {"yes","accept-new"}:
            raise ValueError("Invalid SPOT_HOSTKEY_POLICY")
        if live:
            if not all((self.admin,self.image,self.key.is_file(),self.lib.is_file(),
                        self.script.is_file(),shutil.which("ssh"))):
                raise ValueError("Live mode needs gateway admin token, image, SSH key, ssh, .so and gateway file")
            with self.lib.open("rb") as f:
                self.sha = hashlib.file_digest(f,"sha256").hexdigest()


class Rejected(RuntimeError):
    """The provider explicitly reported that the requested action failed."""


class Vast:
    def __init__(self, http, cfg):
        self.http, self.cfg = http,cfg

    def call(self, method, path, **kwargs):
        res = self.http.request(method,API+path,
                   headers={"Authorization":"Bearer "+self.cfg.api_key}, **kwargs)
        res.raise_for_status()
        obj = res.json()
        if not isinstance(obj,dict):
            raise ValueError("Unexpected Vast response")
        if obj.get("success") is False:
            raise Rejected(f"Vast rejected {method} {path}")
        return obj

    def offers(self):
        query = {"type":"bid","verified":{"eq":True},"rentable":{"eq":True},"rented":{"eq":False},
                 "gpu_arch":{"eq":"nvidia"},"num_gpus":{"eq":1},"cpu_arch":{"eq":"amd64"},
                 "gpu_ram":{"gte":numeric("SPOT_MIN_GPU_MB",8192,1,1048576)},
                 "direct_port_count":{"gte":1},"disk_space":{"gte":self.cfg.disk},
                 "allocated_storage":self.cfg.disk,"dph_total":{"lte":self.cfg.max_price},
                 "order":[["dph_total","asc"]],"limit":100}
        if os.getenv("SPOT_GPU_NAME"):
            query["gpu_name"] = {"eq":os.environ["SPOT_GPU_NAME"]}
        if os.getenv("SPOT_MIN_CUDA"):
            query["cuda_max_good"] = {"gte":numeric("SPOT_MIN_CUDA",0,1,100,float)}
        if os.getenv("SPOT_MIN_CC"):
            query["compute_cap"] = {"gte":numeric("SPOT_MIN_CC",0,100,10000)}
        out = []
        for offer in self.call("GET","/api/v0/bundles/",params={"q":json.dumps(query)})["offers"]:
            bid = float(offer.get("min_bid") or 0)
            price = float(offer.get("dph_total") or 0)
            if 0 < bid <= self.cfg.max_price and 0 < price <= self.cfg.max_price:
                out.append(dict(offer=int(offer["id"]),gpu=offer.get("gpu_name"),bid=bid,usd_h=price))
        return sorted(out,key=lambda x:(x["usd_h"],x["bid"],x["offer"]))

    def inventory(self):
        rows, seen, params = {}, set(), {"limit":25}
        while True:
            page = self.call("GET","/api/v1/instances",params=params)
            for r in page["instances"]:
                rows[int(r["id"])] = r
            token = page.get("next_token")
            if not token:
                return rows
            if token in seen:
                raise RuntimeError("Vast repeated an inventory cursor")
            seen.add(token)
            params["after_token"] = token

    def create(self, offer, label):
        answer = self.call("PUT",f"/api/v0/asks/{offer['offer']}/",
                       json={"client_id":"me","label":label,"image":self.cfg.image,"disk":self.cfg.disk,
                             "runtype":"ssh_direct","price":offer["bid"]})
        contract = int(answer["new_contract"])
        if contract < 1:
            raise RuntimeError("Invalid instance ID")
        return contract

    def destroy(self, ident):
        try:
            self.call("DELETE",f"/api/v0/instances/{ident}/")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise


class FleetState:
    def __init__(self, root):
        root.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.path = root/"state.json"
        self.lock = (root/"controller.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
        else:
            self.data = {"owner":uuid.uuid4().hex[:16],"last_scale":0,"leases":{}}
            self.save()
        self.leases = self.data["leases"]

    def save(self):
        with tempfile.NamedTemporaryFile(mode="w",dir=self.path.parent,delete=False) as f:
            json.dump(self.data,f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name,self.path)
        fd = os.open(self.path.parent,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def intent(self, offer):
        label = "tr-"+self.data["owner"]+"-"+uuid.uuid4().hex[:12]
        rec = {"label":label,"id":None,"stage":"requesting","created":time.time(),
               "token":secrets.token_hex(32),"offer":offer,"port":0,"last_ok":0}
        self.leases[label] = rec
        self.data["last_scale"] = time.time()
        self.save()  # Make intent durable BEFORE a network call that may create a paid resource.
        return rec


class Load:
    def __init__(self):
        self.previous = None
        self.high = self.low = 0.

    def sample(self, m, max_gap):
        now = time.monotonic()
        cur = (now,m["epoch"],float(m["busy_seconds"]),float(m["capacity_seconds"]))
        prev, self.previous = self.previous, cur
        if prev and prev[1] == cur[1] and 0 < cur[0]-prev[0] <= max_gap and cur[3] > prev[3]:
            dt = cur[0]-prev[0]
            ratio = (cur[2]-prev[2])/(cur[3]-prev[3])
            if math.isfinite(ratio) and 0 <= ratio <= 1.00001:
                self.high = self.high+dt if ratio > .7 else 0.
                self.low = self.low+dt if ratio < .3 else 0.
                return ratio
        self.high = self.low = 0.
        return None


def local_call(http,cfg,method,path,**kwargs):
    res = http.request(method,cfg.gateway+path,headers={"Authorization":"Bearer "+cfg.admin},
                       timeout=5,**kwargs)
    res.raise_for_status()
    return res.json()


def ssh_address(row):
    ip = ipaddress.ip_address(row["public_ipaddr"])
    if not ip.is_global:
        raise ValueError("Vast direct SSH requires a public IP")
    bindings = (row.get("ports") or {}).get("22/tcp") or []
    port = int(bindings[0]["HostPort"]) if bindings else 0
    if not 0 < port <= 65535:
        raise ValueError("Direct SSH port is not ready")
    return str(ip),port


def worker_health(http,rec):
    if not rec["port"]:
        return None
    try:
        r = http.get(f"http://127.0.0.1:{rec['port']}/internal/health",
                     headers={"Authorization":"Bearer "+rec["token"]},timeout=2)
        r.raise_for_status()
        h = r.json()
        if (isinstance(h,dict) and h.get("node") == rec["label"] and h.get("backend") == 1
                and h.get("slots") == 1 and h.get("busy") in (0,1)
                and isinstance(h.get("sha256"),str)):
            return h
    except (httpx.HTTPError,ValueError):
        pass
    return None


def control_path(cfg,rec):
    # OpenSSH limits Unix-domain socket path lengths.
    return str(cfg.root/("mux-"+str(rec["id"])))


def stop_tunnel(cfg, rec):
    path = control_path(cfg,rec)
    if Path(path).exists():
        try:
            subprocess.run(["ssh","-F","/dev/null","-S",path,"-O","exit","localhost"],
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=8)
        except (OSError,subprocess.TimeoutExpired) as exc:
            LOG.warning("Could not close local SSH tunnel for %s: %s",rec["label"],exc)


def choose_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        return sock.getsockname()[1]


def deploy(cfg, rec, endpoint):
    """Run slow SSH, dependency installation and upload off the control loop."""
    ip, port = endpoint
    path = control_path(cfg,rec)
    target = "root@"+ip
    base = ["ssh","-F","/dev/null","-p",str(port),"-i",str(cfg.key),"-S",path,
            "-o","BatchMode=yes","-o","IdentitiesOnly=yes","-o","ConnectTimeout=8",
            "-o","ServerAliveInterval=10","-o","ServerAliveCountMax=2",
            "-o","HostKeyAlias="+rec["label"],"-o","StrictHostKeyChecking="+cfg.hostkey,
            "-o","UserKnownHostsFile="+str(cfg.root/"known_hosts")]
    checked = subprocess.run(base+["-O","check",target],capture_output=True,timeout=10)
    if checked.returncode:
        forward = f"127.0.0.1:{rec['port']}:127.0.0.1:{REMOTE_PORT}"
        subprocess.run(base+["-fNT","-M","-o","ExitOnForwardFailure=yes","-L",forward,target],
                       check=True,timeout=20,stdout=subprocess.DEVNULL)
    with httpx.Client(trust_env=False) as client:
        ready = worker_health(client,rec)
        if ready and ready["sha256"] == cfg.sha:
            return
    exports = {"ROUTER_ROLE":"worker","ROUTER_HOST":"127.0.0.1","ROUTER_PORT":str(REMOTE_PORT),
               "ROUTER_LIB":REMOTE+"/libtensor_router.so","ROUTER_WORKER_TOKEN":rec["token"],
               "ROUTER_NODE":rec["label"],"ROUTER_REQUIRE_CUDA":"1","ROUTER_SLOTS":"1"}
    script = ("#!/bin/sh\nset -eu\numask 077\ncd "+REMOTE+"\n"+
              "\n".join("export "+k+"="+shlex.quote(v) for k,v in exports.items())+
              "\npython3 -c 'import sys; assert sys.version_info >= (3,11)'\n"
              "if ! python3 -c 'import fastapi,uvicorn,httpx' 2>/dev/null; then\n"
              "  python3 -m venv --system-site-packages .venv\n"
              "  . .venv/bin/activate\n  python3 -m pip install "+shlex.join(REQUIREMENTS)+"\nfi\n"
              "exec python3 gateway_server.py\n").encode()
    with tempfile.TemporaryFile() as bundle:
        with tarfile.open(fileobj=bundle,mode="w") as archive:
            archive.add(cfg.lib,arcname="libtensor_router.so",recursive=False)
            archive.add(cfg.script,arcname="gateway_server.py",recursive=False)
            item = tarfile.TarInfo("start-worker.sh")
            item.mode,item.size = 0o700,len(script)
            archive.addfile(item,io.BytesIO(script))
        bundle.seek(0)
        # Hold flock for the lifetime of the worker. A retry cannot bind a second worker.
        # Atomic rename keeps the old inode alive if a worker still maps its .so.
        remote = (f"umask 077 && mkdir -p {REMOTE} && cd {REMOTE} && "
                  "stage=$(mktemp -d ./upload.XXXXXXXX) && trap 'rm -rf -- \"$stage\"' EXIT && "
                  "tar xf - -C \"$stage\" && "
                  f"(cd \"$stage\" && echo '{cfg.sha}  libtensor_router.so' | sha256sum -c - >/dev/null) && "
                  "mv -f \"$stage\"/libtensor_router.so \"$stage\"/gateway_server.py \"$stage\"/start-worker.sh . && "
                  "{ nohup flock -n worker.lock sh start-worker.sh </dev/null >>worker.log 2>&1 & }")
        subprocess.run(base+[target,remote],stdin=bundle,stdout=subprocess.DEVNULL,
                       check=True,timeout=min(240,cfg.boot_timeout))


class Controller:
    def __init__(self,cfg,http,market,state,pool):
        self.cfg,self.http,self.market,self.state,self.pool = cfg,http,market,state,pool
        self.load = Load()
        self.tasks = {}
        self.attempt = {}

    def unregister(self,rec):
        return local_call(self.http,self.cfg,"DELETE","/internal/workers/"+rec["label"])["busy"]

    def draining(self,rec,reason):
        if rec["stage"] not in {"draining","destroying"}:
            rec.update(stage="draining",drain_started=time.time())
            self.state.data["last_scale"] = time.time()
            self.state.save()
            LOG.info("Draining %s (%s)",rec["label"],reason)

    def collect_tasks(self):
        for label,job in self.tasks.copy().items():
            if job.done():
                del self.tasks[label]
                try:
                    job.result()
                except Exception as exc:
                    LOG.warning("Bootstrap %s: %s",label,exc)

    def remove(self,rec):
        stop_tunnel(self.cfg,rec)
        del self.state.leases[rec["label"]]
        self.attempt.pop(rec["label"],None)
        self.state.save()

    def release(self,rec):
        expired = time.time()-rec["drain_started"] >= self.cfg.drain_timeout
        if rec["stage"] != "destroying":
            try:
                busy = self.unregister(rec)
            except httpx.HTTPError:
                busy = None
            health = worker_health(self.http,rec)
            remote_idle = health is not None and health["busy"] == 0
            never_exposed = not rec.get("exposed", bool(rec["last_ok"]))
            idle = busy == 0 and (remote_idle or never_exposed) and rec["label"] not in self.tasks
            if not idle and not expired:
                return
            if not idle:
                LOG.warning("Drain deadline reached for %s",rec["label"])
            rec["stage"] = "destroying"
            self.state.save()
        stop_tunnel(self.cfg,rec)
        self.market.destroy(rec["id"])
        LOG.info("Requested deletion of contract %s",rec["id"])
        # Keep the ID until a complete inventory confirms disappearance.

    def reconcile(self,rec,rows,drain_all,gateway_ok):
        label = rec["label"]
        matches = [r for r in rows.values() if r.get("label") == label]
        if len(matches) > 1:
            raise RuntimeError("Provider has duplicate instance labels for "+label)
        if rec["id"] is None:
            if not matches:
                LOG.warning("Awaiting order reconciliation for %s (new orders paused)",label)
                return
            rec.update(id=int(matches[0]["id"]),stage="starting")
            self.state.save()
        row = rows.get(rec["id"])
        if row is None:
            # Delayed inventory immediately after create must not re-trigger an order.
            if rec["stage"] == "destroying":
                self.remove(rec)
            elif rec.get("missing_since") is None:
                rec["missing_since"] = time.time()
                self.state.save()
            else:
                if gateway_ok:
                    self.unregister(rec)
                if time.time()-rec["missing_since"] >= max(120,self.cfg.boot_timeout):
                    self.remove(rec)
            return
        if row.get("label") != label:
            raise RuntimeError(f"Contract {rec['id']} has a different label; verify ownership")
        if rec.pop("missing_since",None) is not None:
            self.state.save()
        if drain_all:
            self.draining(rec,"operator drain")
        if rec["stage"] in {"draining","destroying"}:
            self.release(rec)
            return
        running = row.get("actual_status") == "running"
        worker_ok = False
        if running:
            h = worker_health(self.http,rec)
            if h and h.get("sha256") == self.cfg.sha and gateway_ok:
                worker_ok = True
                # A lost registration reply may still have admitted jobs.
                if not rec.get("exposed"):
                    rec["exposed"] = True
                    self.state.save()
                try:
                    local_call(self.http,self.cfg,"PUT","/internal/workers/"+label,
                               json={"port":rec["port"],"slots":h["slots"],
                                     "token":rec["token"],"ttl":self.cfg.ttl})
                except httpx.HTTPError as exc:
                    LOG.warning("Could not register %s: %s",label,exc)
                else:
                    rec.update(stage="ready",last_ok=time.time())
                    self.state.save()
                    return
        if rec["stage"] == "ready":
            rec["stage"] = "recovering"
            self.state.save()
        if time.time()-(rec["last_ok"] or rec["created"]) >= self.cfg.boot_timeout:
            self.draining(rec,"readiness timeout or preemption")
            self.release(rec)
            return
        if gateway_ok:
            self.unregister(rec)
        if not running or not gateway_ok or worker_ok or label in self.tasks:
            return
        if time.monotonic()-self.attempt.get(label,-math.inf) < 30:
            return
        endpoint = ssh_address(row)
        if rec["port"] and not Path(control_path(self.cfg,rec)).exists():
            # A restarted host may have reassigned this ephemeral port.
            with socket.socket() as sock:
                try:
                    sock.bind(("127.0.0.1",rec["port"]))
                except OSError:
                    rec["port"] = 0
        if not rec["port"]:
            rec["port"] = choose_port()
            self.state.save()
        self.attempt[label] = time.monotonic()
        self.tasks[label] = self.pool.submit(deploy,self.cfg,rec.copy(),endpoint)

    def scale(self,ratio):
        if ratio is None or time.time()-self.state.data["last_scale"] < self.cfg.cooldown:
            return
        leases = list(self.state.leases.values())
        if any(r["stage"] != "ready" or r.get("missing_since") for r in leases):
            return
        if ratio > .7 and self.load.high >= self.cfg.high and len(leases) < self.cfg.max_nodes:
            offers = self.market.offers()
            if not offers:
                LOG.info("No eligible spot offer within the price ceiling")
                return
            rec = self.state.intent(offers[0])
            LOG.info("Ordering %s at bid %.6f USD/h",rec["label"],offers[0]["bid"])
            try:
                ident = self.market.create(offers[0],rec["label"])
            except Rejected:
                del self.state.leases[rec["label"]]
                self.state.save()
                raise
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in {400,401,403,404,409,422,429}:
                    # Provider explicitly declined the order. Try a fresh offer after cooldown.
                    del self.state.leases[rec["label"]]
                    self.state.save()
                raise
            rec.update(id=ident,stage="starting")
            self.state.save()
            self.load.high = 0
        elif ratio < .3 and self.load.low >= self.cfg.low and leases:
            rec = max(leases,key=lambda r:r["offer"]["usd_h"])
            self.draining(rec,"low load")
            self.release(rec)
            self.load.low = 0

    def tick(self,drain_all):
        self.collect_tasks()
        rows = self.market.inventory()
        gateway_ok,ratio = False,None
        try:
            metrics = local_call(self.http,self.cfg,"GET","/internal/metrics")
            gateway_ok = drain_all or metrics["sha256"] == self.cfg.sha
            if not gateway_ok:
                LOG.error("Gateway library SHA-256 differs from deployment artifact")
            else:
                ratio = self.load.sample(metrics,max(30,3*self.cfg.poll))
        except httpx.HTTPError as exc:
            LOG.warning("Gateway metrics unavailable: %s",exc)
        for rec in list(self.state.leases.values()):
            try:
                self.reconcile(rec,rows,drain_all,gateway_ok)
            except (httpx.HTTPError,KeyError,ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
                LOG.warning("Reconcile %s: %s",rec["label"],exc)
                # Avoid new purchases on an incomplete view of this fleet.
                ratio = None
        if not drain_all and gateway_ok:
            self.scale(ratio)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apply",action="store_true",help="enable paid resource lifecycle")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--offers",action="store_true",help="print eligible offers, then exit")
    mode.add_argument("--once",action="store_true",help="one read-only observation")
    mode.add_argument("--drain",action="store_true",help="destroy this controller's leases after draining")
    mode.add_argument("--forget-unconfirmed",metavar="LABEL",help="resolve a verified failed order")
    args = p.parse_args()
    if (args.drain or args.forget_unconfirmed) and not args.apply:
        p.error("--drain and --forget-unconfirmed require --apply")
    if args.apply and (args.offers or args.once):
        p.error("--offers and --once are read-only")
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = Settings(args.apply and not (args.drain or args.forget_unconfirmed))
    if not args.offers and not cfg.admin and not args.forget_unconfirmed:
        p.error("Set ROUTER_ADMIN_TOKEN")
    with httpx.Client(timeout=12,trust_env=False) as http:
        market = Vast(http,cfg)
        if args.offers:
            print(json.dumps(market.offers(),indent=2))
            return
        if not args.apply:
            load = Load()
            while True:
                first = local_call(http,cfg,"GET","/internal/metrics")
                load.sample(first,max(30,3*cfg.poll))
                time.sleep(cfg.poll)
                second = local_call(http,cfg,"GET","/internal/metrics")
                ratio = load.sample(second,max(30,3*cfg.poll))
                print(json.dumps({"mode":"read-only","utilization":ratio,
                                  "cheapest":next(iter(market.offers()),None)}),flush=True)
                if args.once:
                    return
        state = FleetState(cfg.root)
        if args.forget_unconfirmed:
            label = args.forget_unconfirmed
            r = state.leases.get(label)
            if not r or r["id"] is not None or any(x.get("label") == label for x in market.inventory().values()):
                p.error("Only an unresolved intent absent from the full provider inventory can be forgotten")
            del state.leases[label]
            state.save()
            return
        if len(str(cfg.root/"mux-999999999999")) > 100:
            p.error("Use a shorter SPOT_STATE path for OpenSSH control sockets")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            controller = Controller(cfg,http,market,state,pool)
            while not args.drain or state.leases:
                try:
                    controller.tick(args.drain)
                except (httpx.HTTPError,ValueError,KeyError,RuntimeError,OSError) as exc:
                    LOG.warning("Control loop will reconcile again: %s",exc)
                if not args.drain or state.leases:
                    time.sleep(cfg.poll)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
