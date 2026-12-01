"""Local system telemetry API used by the JARVIS HUD."""

import logging
import shutil
import subprocess
import time
from typing import Callable, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

import psutil

logger = logging.getLogger("saileshgpt.jarvis.telemetry")
psutil.cpu_percent(None)


def _gpu_load() -> Optional[float]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("GPU telemetry unavailable", exc_info=exc)
        return None
    values = result.stdout.strip().splitlines()
    if not values:
        return None
    try:
        return float(values[0])
    except ValueError as exc:
        logger.debug("GPU telemetry returned an invalid value", exc_info=exc)
        return None


def _cpu_temp() -> Optional[float]:
    """Return a CPU temperature where the operating system exposes one."""
    get_sensors = getattr(psutil, "sensors_temperatures", None)
    if get_sensors is None:
        return None
    try:
        for entries in get_sensors().values():
            for entry in entries:
                if entry.current is not None:
                    return float(entry.current)
    except (AttributeError, NotImplementedError, OSError) as exc:
        logger.debug("CPU temperature telemetry unavailable", exc_info=exc)
    return None


def _snapshot() -> dict[str, float | int | str | None]:
    memory = psutil.virtual_memory()
    return {
        "time": time.time(),
        "cpu_percent": psutil.cpu_percent(None),
        "cpu_cores": psutil.cpu_count(logical=True),
        "cpu_temp": _cpu_temp(),
        "ram_percent": memory.percent,
        "ram_total_gb": round(memory.total / 1024**3),
        "gpu_load": _gpu_load(),
    }


def build_telemetry_router(
    get_session_id: Callable[[Request], str],
    is_local_request: Callable[[Request], bool],
) -> APIRouter:
    router = APIRouter()

    @router.get("/jarvis/telemetry")
    async def telemetry(request: Request):
        get_session_id(request)  # same cookie session as the rest of the app
        if not is_local_request(request):
            raise HTTPException(status_code=403, detail="Telemetry is only available from this computer.")
        data = await run_in_threadpool(_snapshot)
        data["client_ip"] = request.client.host if request.client else None
        return data

    return router