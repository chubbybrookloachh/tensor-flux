import math
import time
from dataclasses import dataclass, field


@dataclass
class NodeFlow:
    ewma_ms: float = 10.0
    error_pressure: float = 0.0
    choked_until: float = 0.0
    last_update: float = field(default_factory=time.monotonic)


class FlowRouter:
    def __init__(self, choke_threshold: float = 3.0, choke_seconds: float = 15.0,
                 valve_threshold: float = 50.0, decay_half_life: float = 20.0):
        self.nodes: dict[str, NodeFlow] = {}
        self.choke_threshold = choke_threshold
        self.choke_seconds = choke_seconds
        self.valve_threshold = valve_threshold
        self.decay_half_life = decay_half_life
        self.global_pressure: float = 0.0
        self.last_global_update: float = time.monotonic()

    def _decay(self, value: float, dt: float) -> float:
        if dt <= 0:
            return value
        return value * math.pow(0.5, dt / self.decay_half_life)

    def _get(self, name: str, now: float) -> NodeFlow:
        st = self.nodes.get(name)
        if st is None:
            st = NodeFlow(last_update=now)
            self.nodes[name] = st
        else:
            dt = now - st.last_update
            st.error_pressure = self._decay(st.error_pressure, dt)
            st.last_update = now
        return st

    def _update_global(self, now: float, delta: float = 0.0) -> None:
        dt = now - self.last_global_update
        self.global_pressure = max(0.0, self._decay(self.global_pressure, dt) + delta)
        self.last_global_update = now

    def pick(self, avail, now: float):
        open_nodes = [n for n in avail if self._get(n.name, now).choked_until <= now]
        candidates = open_nodes if open_nodes else avail

        def score(n):
            st = self._get(n.name, now)
            load_ratio = n.busy / max(1, n.slots)
            return (load_ratio + (st.ewma_ms / 100.0) + (st.error_pressure * 2.0), n.last_pick)

        return min(candidates, key=score)

    def record_success(self, name: str, native_ns: int, counts: tuple) -> None:
        now = time.monotonic()
        st = self._get(name, now)
        ms = max(0.001, native_ns / 1e6)
        st.ewma_ms = 0.8 * st.ewma_ms + 0.2 * ms
        st.error_pressure = max(0.0, st.error_pressure - 0.5)
        dropped = sum(counts[1:]) if len(counts) > 1 else 0
        self._update_global(now, delta=(ms / 10.0) + (dropped * 0.05))

    def record_error(self, name: str) -> None:
        now = time.monotonic()
        st = self._get(name, now)
        st.error_pressure += 1.5
        if st.error_pressure >= self.choke_threshold:
            st.choked_until = now + self.choke_seconds
        self._update_global(now, delta=5.0)

    def snapshot(self) -> dict:
        now = time.monotonic()
        self._update_global(now)
        return {
            "global_pressure": round(self.global_pressure, 3),
            "valve_open": self.global_pressure >= self.valve_threshold,
            "nodes": {
                k: {
                    "ewma_ms": round(self._get(k, now).ewma_ms, 3),
                    "error_pressure": round(self._get(k, now).error_pressure, 3),
                    "choked": self._get(k, now).choked_until > now,
                }
                for k in self.nodes
            },
        }
