
import asyncio
import json
import logging
import os
import uuid

from pathlib import Path
from filelock import FileLock, Timeout

logger = logging.getLogger("ngsf.queue")


class NGSFQueue:
    def __init__(self, base_dir, handler, concurrency=2, poll_interval=2):
        self.base_dir = Path(base_dir)
        self.handler = handler
        self.concurrency = concurrency
        self.poll_interval = poll_interval

        self.queue_dir = self.base_dir / "jobs"
        self.queued_dir = self.queue_dir / "queued"
        self.running_dir = self.queue_dir / "running"
        self.completed_dir = self.queue_dir / "completed"
        self.failed_dir = self.queue_dir / "failed"
        self.lock_dir = self.queue_dir / "locks"
        self.job_lock_dir = self.lock_dir / "jobs"

        for directory in (
            self.queued_dir,
            self.running_dir,
            self.completed_dir,
            self.failed_dir,
            self.job_lock_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        self.slot_locks = [
            FileLock(str(self.lock_dir / f"slot_{i}.lock"))
            for i in range(concurrency)
        ]

        self.stop_event = asyncio.Event()
        self.task = None

    def _write_json(self, path, data):
        temp_path = path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        os.replace(temp_path, path)

    def submit(self, params):
        job_id = str(uuid.uuid4())

        job = {
            "job_id": job_id,
            "status": "queued",
            "message": "Waiting for an available fitting slot.",
            "params": params,
            "result": None,
            "error": None,
        }

        self._write_json(self.queued_dir / f"{job_id}.json", job)
        return job

    def get_job(self, job_id):
        for directory in (
            self.queued_dir,
            self.running_dir,
            self.completed_dir,
            self.failed_dir,
        ):
            path = directory / f"{job_id}.json"
            if path.is_file():
                with open(path, encoding="utf-8") as f:
                    return json.load(f)

        return None

    def _recover_abandoned_jobs(self):
        """Requeue jobs whose worker no longer holds its job lock."""
        for path in list(self.running_dir.glob("*.json")):
            job_id = path.stem
            lock = FileLock(
                str(self.job_lock_dir / f"{job_id}.lock")
            )

            try:
                lock.acquire(timeout=0)
            except Timeout:
                # Another worker is still processing this job.
                continue

            try:
                if not path.exists():
                    continue

                with open(path, encoding="utf-8") as f:
                    job = json.load(f)

                job["status"] = "queued"
                job["message"] = (
                    "Previous worker stopped unexpectedly. "
                    "Job has been requeued."
                )

                destination = self.queued_dir / path.name
                os.replace(path, destination)
                self._write_json(destination, job)

                logger.warning("Recovered abandoned job %s", job_id)

            finally:
                lock.release()

    def _claim_job(self):
        for path in sorted(self.queued_dir.glob("*.json")):
            job_id = path.stem
            lock = FileLock(
                str(self.job_lock_dir / f"{job_id}.lock")
            )

            try:
                lock.acquire(timeout=0)
            except Timeout:
                continue

            try:
                if not path.exists():
                    lock.release()
                    continue

                destination = self.running_dir / path.name

                try:
                    os.rename(path, destination)
                except FileNotFoundError:
                    lock.release()
                    continue

                with open(destination, encoding="utf-8") as f:
                    job = json.load(f)

                job["status"] = "running"
                job["message"] = "NGSF fitting is in progress."
                self._write_json(destination, job)

                return job, destination, lock

            except Exception:
                lock.release()
                raise

        return None

    async def _process_job(self, job, path):
        try:
            result = await self.handler(
                job["job_id"],
                job["params"],
            )
    
            job["status"] = "completed"
            job["message"] = "NGSF fitting completed successfully."
            job["result"] = result
            job["error"] = None
    
            # Update the existing running file first.
            self._write_json(path, job)
    
            # Then move it into the completed directory.
            destination = self.completed_dir / path.name
            os.replace(path, destination)
    
            logger.info("Job %s completed", job["job_id"])
    
        except Exception as exc:
            logger.exception("Job %s failed", job["job_id"])
    
            job["status"] = "failed"
            job["message"] = "NGSF fitting failed."
            job["error"] = str(exc)
    
            # Update the existing running file first.
            self._write_json(path, job)
    
            # Then move it into the failed directory.
            destination = self.failed_dir / path.name
            os.replace(path, destination)

    async def _worker_loop(self):
        while not self.stop_event.is_set():
            self._recover_abandoned_jobs()

            slot = None

            for candidate in self.slot_locks:
                try:
                    candidate.acquire(timeout=0)
                    slot = candidate
                    break
                except Timeout:
                    continue

            if slot is None:
                await asyncio.sleep(self.poll_interval)
                continue

            claimed = None

            try:
                claimed = self._claim_job()

                if claimed is None:
                    slot.release()
                    await asyncio.sleep(self.poll_interval)
                    continue

                job, path, job_lock = claimed

                try:
                    await self._process_job(job, path)
                finally:
                    job_lock.release()

            except Exception:
                logger.exception("Queue worker encountered an error")

            finally:
                if slot.is_locked:
                    slot.release()

    async def start(self):
        self.stop_event.clear()
        self.task = asyncio.create_task(self._worker_loop())

    async def stop(self):
        self.stop_event.set()

        if self.task:
            await self.task

