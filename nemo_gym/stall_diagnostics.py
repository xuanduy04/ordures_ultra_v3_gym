import asyncio
import faulthandler
import os
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

from aiohttp import ClientSession, TraceConfig


# How often the event loop ticks the watchdog.
LOOP_TICK_INTERVAL_S = 2.0
# A tick that arrives this late is printed as a blocked event loop.
LOOP_LAG_REPORT_THRESHOLD_S = 10.0
# While the event loop does not tick, the stacks of all threads are dumped every this many seconds.
LOOP_STALL_DUMP_TIMEOUT_S = 120.0
# Outbound requests in flight for longer than this are printed, at most once per interval.
INFLIGHT_REPORT_MIN_AGE_S = 1800.0
INFLIGHT_REPORT_INTERVAL_S = 300.0

_NAME: Optional[str] = None
_TICK_HANDLE: Optional[Any] = None
_LAST_TICK_TIME: float = 0.0
_MAX_LOOP_LAG_S: float = 0.0
_LAST_INFLIGHT_REPORT_CHECK_TIME: float = 0.0
# id(aiohttp trace context) -> (destination, start time) of every outbound request waiting for its response
_INFLIGHT_REQUESTS: Dict[int, Tuple[str, float]] = {}


def _tick() -> None:
    global _TICK_HANDLE, _LAST_TICK_TIME, _MAX_LOOP_LAG_S, _LAST_INFLIGHT_REPORT_CHECK_TIME

    now = time.monotonic()
    lag = now - _LAST_TICK_TIME - LOOP_TICK_INTERVAL_S
    _LAST_TICK_TIME = now
    _MAX_LOOP_LAG_S = max(_MAX_LOOP_LAG_S, lag)
    if lag > LOOP_LAG_REPORT_THRESHOLD_S:
        print(f"[stall_diagnostics {_NAME} pid={os.getpid()}] event loop was blocked for {lag:.1f}s", flush=True)

    if now - _LAST_INFLIGHT_REPORT_CHECK_TIME >= INFLIGHT_REPORT_INTERVAL_S:
        _LAST_INFLIGHT_REPORT_CHECK_TIME = now
        old_requests = {
            destination: entry
            for destination, entry in get_inflight_summary().items()
            if entry["oldest_s"] >= INFLIGHT_REPORT_MIN_AGE_S
        }
        if old_requests:
            details = ", ".join(
                f"{destination} x{entry['count']} (oldest {entry['oldest_s']:.0f}s)"
                for destination, entry in sorted(old_requests.items())
            )
            print(
                f"[stall_diagnostics {_NAME} pid={os.getpid()}] outbound requests in flight "
                f"for over {INFLIGHT_REPORT_MIN_AGE_S:.0f}s: {details}",
                flush=True,
            )

    # Re-armed by every tick, so the stacks are only dumped once the event loop stops running. The dump is written by
    # a C thread that does not need the GIL, so it also shows a loop stuck inside a call that never releases it.
    try:
        faulthandler.dump_traceback_later(LOOP_STALL_DUMP_TIMEOUT_S, repeat=True, file=sys.stderr)
    except Exception:
        # stderr without a file descriptor: the lag report above still works.
        pass

    _TICK_HANDLE = asyncio.get_running_loop().call_later(LOOP_TICK_INTERVAL_S, _tick)


def start_stall_diagnostics(name: str) -> None:
    """
    Start the event loop watchdog of this process. Must be called from the running event loop to watch.
    Calling it again while it runs is a no-op.

    Args:
        name: str
            Shown in the printed lines, e.g. the server name.
    """
    global _NAME, _LAST_TICK_TIME, _LAST_INFLIGHT_REPORT_CHECK_TIME

    if _TICK_HANDLE is not None:
        return

    _NAME = name
    now = time.monotonic()
    _LAST_TICK_TIME = now - LOOP_TICK_INTERVAL_S
    _LAST_INFLIGHT_REPORT_CHECK_TIME = now
    _tick()


def stop_stall_diagnostics() -> None:
    global _TICK_HANDLE

    if _TICK_HANDLE is None:
        return

    _TICK_HANDLE.cancel()
    _TICK_HANDLE = None
    faulthandler.cancel_dump_traceback_later()


def pop_max_loop_lag_s() -> float:
    """
    Returns the longest time the event loop was blocked since the previous call, and resets it.
    """
    global _MAX_LOOP_LAG_S

    max_loop_lag_s = _MAX_LOOP_LAG_S
    _MAX_LOOP_LAG_S = 0.0
    return max(max_loop_lag_s, 0.0)


def make_inflight_trace_config() -> TraceConfig:
    """
    Tracks every request of an aiohttp session from the moment it is issued until its response starts or it fails,
    so that `get_inflight_summary` can tell which destination this process is waiting on.
    """

    async def on_request_start(session: ClientSession, trace_config_ctx: SimpleNamespace, params: Any) -> None:
        url = params.url
        _INFLIGHT_REQUESTS[id(trace_config_ctx)] = (
            f"{params.method} {url.host}:{url.port}{url.path}",
            time.monotonic(),
        )

    async def on_request_done(session: ClientSession, trace_config_ctx: SimpleNamespace, params: Any) -> None:
        _INFLIGHT_REQUESTS.pop(id(trace_config_ctx), None)

    trace_config = TraceConfig()
    trace_config.on_request_start.append(on_request_start)
    trace_config.on_request_end.append(on_request_done)
    trace_config.on_request_exception.append(on_request_done)
    return trace_config


def get_inflight_summary() -> Dict[str, Dict[str, Any]]:
    """
    Returns, per destination ("METHOD host:port/path"), the number of outbound requests in flight and the age of the
    oldest one in seconds.
    """
    now = time.monotonic()
    summary: Dict[str, Dict[str, Any]] = {}
    for destination, start_time in list(_INFLIGHT_REQUESTS.values()):
        entry = summary.setdefault(destination, {"count": 0, "oldest_s": 0.0})
        entry["count"] += 1
        entry["oldest_s"] = max(entry["oldest_s"], round(now - start_time, 1))
    return summary


def get_liveness_report() -> Dict[str, Any]:
    return {
        "status": "ok",
        "pid": os.getpid(),
        "max_loop_lag_s": round(pop_max_loop_lag_s(), 1),
        "inflight": get_inflight_summary(),
    }
