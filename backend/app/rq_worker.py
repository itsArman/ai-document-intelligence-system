"""Optional Redis/RQ worker (scale-out profile).

Default queue is the persistent DB table (zero extra services). For
multi-host scale-out: install requirements-optional.txt, set
QUEUE_BACKEND=rq and REDIS_URL=redis://..., run this module as the
worker process (docker compose --profile scale up). Job semantics are
the same: claim -> run_job -> finish; RQ retries failed jobs.
"""

import os


def run_job_by_id(doc_id: str) -> None:
    from . import db
    from .main import run_job

    doc = db.get_document(doc_id)
    if doc:
        run_job(doc["id"], doc["filename"])


def main() -> None:
    from redis import Redis
    from rq import Queue, Worker

    conn = Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    Worker([Queue("docintel", connection=conn)], connection=conn).work()


if __name__ == "__main__":
    main()
