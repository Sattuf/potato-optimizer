# ADR 0002: In-process job queue for the API (Redis/RQ deferred)

- Status: accepted (task 10)
- Date: 2026-12-14

## Context

`POST /optimize` can take from seconds (surrogate) to minutes (AquaCrop), so it must
return at once with a job id and let the client poll `GET /jobs/{id}`. The reference
architecture names Celery/RQ + Redis for this. The project runs on one small machine,
with one user at a time during development and the thesis defense.

## Decision

Run jobs in a bounded `ThreadPoolExecutor` inside the API process, behind a small
`JobManager` class (`submit`, `get`, `shutdown`). Limits from `configs/api.yaml`:
at most `max_active_jobs` running, `max_queued_jobs` waiting (else HTTP 503), and only
the newest `max_stored_jobs` results kept.

## Consequences

- No Redis container, no worker process, nothing to keep in sync: `docker compose up`
  starts two services (API, UI) instead of four.
- Jobs are lost if the API restarts, and the pool lives in one process: the API must run
  with a single uvicorn worker. Acceptable for a single-farm decision tool; not for a
  public multi-user service.
- AquaCrop runs in threads; Python's GIL limits it to about one core per process.
  The surrogate path is fast enough that this does not matter for the UI.
- Moving to RQ later only replaces `JobManager`: the web layer and `solve()` do not change.
