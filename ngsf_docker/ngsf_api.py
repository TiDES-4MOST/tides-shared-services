
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from pathlib import Path
from astropy.table import Table
from filelock import FileLock

import asyncio
import logging
import pandas as pd
import numpy as np
import shutil
import sys
import os

from queue_manager import NGSFQueue


logger = logging.getLogger("startup")

BASE_DIR = Path("/ngsf_api_runs").resolve()
NGSF_SCRIPT = (Path.cwd() / "NGSF" / "run_ngsf.py").resolve()

STARTUP_LOCK = BASE_DIR / "startup.lock"
STARTUP_MARKER = BASE_DIR / "startup.ready"

app = FastAPI()
ngsf_startup_complete = False


class Params(BaseModel):
    spectrum: str | None = "sn2003jo.dat"
    z: float | None = 0.0
    z_min: float | None = 0.0
    z_max: float | None = 0.1
    z_int: float | None = 0.01
    resolution: float | None = 20
    lower_lam: float | None = 0.00
    upper_lam: float | None = 0.0
    mask_galaxy: bool | None = True
    mask_telluric: bool | None = True
    epoch_high: int | None = 0
    epoch_low: int | None = 0
    alam_high: float | None = 2.0
    alam_low: float | None = -2.0
    alam_interval: float | None = 0.2
    output_dir: str


def validate_output_directory(output_dir):
    output_path = Path(output_dir).resolve()

    try:
        output_path.relative_to(BASE_DIR)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Output directory must be inside /ngsf_api_runs"
        )

    return output_path


async def execute_ngsf_job(job_id, params):
    """
    Executes one NGSF fit in an isolated workspace.

    params is a dictionary supplied by queue.submit().
    """

    job_dir = BASE_DIR / "workspaces" / job_id
    input_dir = job_dir / "input"
    results_dir = job_dir / "results"

    input_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Convert masks to the integer values expected by NGSF.
    mask_galaxy = int(bool(params["mask_galaxy"]))
    mask_telluric = int(bool(params["mask_telluric"]))

    # Read the submitted spectrum.
    spectrum_path = Path(params["spectrum"]).resolve()

    if not spectrum_path.is_file():
        raise FileNotFoundError(
            f"Input spectrum not found: {spectrum_path}"
        )

    try:
        hdult = Table.read(str(spectrum_path), format="fits")
    except Exception:
        hdult = Table.read(str(spectrum_path), format="ascii")

    try:
        wl = hdult["WAVE"][0]
    except (KeyError, IndexError):
        wl = hdult["Wavelength"]

    try:
        fl = hdult["FLUX"][0]
    except (KeyError, IndexError):
        fl = hdult["Flux"]

    wl = np.asarray(wl, dtype=float)
    fl = np.asarray(fl, dtype=float)

    if wl.shape != fl.shape or len(wl) == 0:
        raise ValueError("Invalid wavelength or flux arrays.")

    if not np.all(np.isfinite(wl)) or not np.all(np.isfinite(fl)):
        raise ValueError("Spectrum contains non-finite values.")

    ascii_path = input_dir / "spectrum.ascii"

    np.savetxt(
        str(ascii_path),
        np.column_stack([wl, fl]),
        fmt=["%.2f", "%.4e"]
    )

    # Build the NGSF command without shell interpolation.
    command = [
        sys.executable,
        str(NGSF_SCRIPT),
        str(ascii_path),
        "-z", str(params["z"]),
        "--z_range_begin", str(params["z_min"]),
        "--z_range_end", str(params["z_max"]),
        "--z_int", str(params["z_int"]),
        "-r", str(params["resolution"]),
        "--lower_lam", str(params["lower_lam"]),
        "--upper_lam", str(params["upper_lam"]),
        "--mask_galaxy", str(mask_galaxy),
        "--mask_telluric", str(mask_telluric),
        "--epoch_high", str(params["epoch_high"]),
        "--epoch_low", str(params["epoch_low"]),
        "--Alam_high", str(params["alam_high"]),
        "--Alam_low", str(params["alam_low"]),
        "--Alam_interval", str(params["alam_interval"]),
        "--how_many_plots", "0",
        "-s", str(results_dir) + os.sep,
    ]

    logger.info("Starting NGSF job %s", job_id)

    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    stdout, stderr = await process.communicate()

    stdout_text = stdout.decode(errors="replace")
    stderr_text = stderr.decode(errors="replace")

    if process.returncode != 0:
        raise RuntimeError(
            f"NGSF exited with code {process.returncode}.\n"
            f"{stderr_text[-5000:]}"
        )

    csv_path = results_dir / "spectrum.csv"

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"NGSF did not produce the expected file: {csv_path}"
        )

    # Load and sanitise the JSON table.
    df = pd.read_csv(csv_path)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.astype(object).where(pd.notna(df), None)

    # Save to the submitted user's output directory.
    output_dir = validate_output_directory(params["output_dir"])

    job_output_dir = output_dir / job_id
    job_output_dir.mkdir(parents=True, exist_ok=True)

    final_csv = job_output_dir / "spectrum.csv"
    shutil.copy2(csv_path, final_csv)

    logger.info("NGSF job %s completed", job_id)

    return {
        "file_path": str(final_csv),
        "table": df.to_dict(orient="records")[:10],
        "stdout": stdout_text[-10000:],
        "stderr": stderr_text[-10000:],
    }


# IMPORTANT: initialise the queue after execute_ngsf_job is defined.
queue = NGSFQueue(
    base_dir=BASE_DIR,
    handler=execute_ngsf_job,
    concurrency=2,
    poll_interval=2,
)


@app.on_event("startup")
async def startup_event():
    global ngsf_startup_complete

    BASE_DIR.mkdir(parents=True, exist_ok=True)

    try:
        logger.info("Checking NGSF startup...")

        # Only one Uvicorn worker performs the startup test.
        with FileLock(str(STARTUP_LOCK)):
            if not STARTUP_MARKER.exists():

                if not NGSF_SCRIPT.is_file():
                    raise FileNotFoundError(
                        f"NGSF script not found: {NGSF_SCRIPT}"
                    )

                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    str(NGSF_SCRIPT),
                    "sn2003jo.dat",
                    "-z", "1",
                    "--how_many_plots", "0",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )

                stdout, stderr = await process.communicate()

                if process.returncode != 0:
                    raise RuntimeError(
                        stderr.decode(errors="replace")[-5000:]
                    )

                STARTUP_MARKER.write_text("ready")

        ngsf_startup_complete = True
        logger.info("NGSF startup complete.")

    except Exception:
        ngsf_startup_complete = False
        logger.exception("NGSF startup failed.")
        raise

    await queue.start()


@app.on_event("shutdown")
async def shutdown_event():
    await queue.stop()


@app.get("/health")
async def health():
    if not ngsf_startup_complete:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "ngsf_ready": False,
            }
        )

    return {
        "status": "ok",
        "ngsf_ready": True,
    }


@app.post("/ngsf_params/", status_code=202)
async def run_ngsf(params: Params):

    if not ngsf_startup_complete:
        raise HTTPException(
            status_code=503,
            detail="NGSF startup has not completed."
        )

    validate_output_directory(params.output_dir)

    job = queue.submit(params.dict())

    return {
        "success": True,
        "job_id": job["job_id"],
        "status": job["status"],
        "status_url": f"/ngsf_params/{job['job_id']}",
        "message": job["message"],
    }


@app.get("/ngsf_params/{job_id}")
async def get_ngsf_status(job_id: str):

    job = queue.get_job(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Job not found."
        )

    return job

