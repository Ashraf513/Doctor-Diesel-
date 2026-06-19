"""
Admin router — manager-only user CRUD and audit log query.

Endpoints:
    GET  /admin/users                   list all users (no passwords)
    POST /admin/users                   create a user
    DELETE /admin/users/{user_id}       deactivate (soft-delete) a user
    GET  /admin/audit                   last N audit log entries, with optional filters
    GET  /admin/trends                  severity time series for a given fault type
    GET  /admin/feedback                feedback log with NPS score
    GET  /admin/uncertain               low-confidence prediction queue
    POST /admin/uncertain/{id}/label    assign corrected label to a queued sample
    GET  /admin/model/versions          model version manifest
    POST /admin/model/activate          swap active model version
    GET  /admin/model/compare           per-version audit stats
"""

import json
import os
import tempfile
import threading
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Response, status

from src.api.auth import require_role
from src.api.db import create_user, deactivate_user, list_users
from src.api.schemas import LabelCorrection, UncertainSample, UserCreate, UserRecord
from src.data.constants import REPO_ROOT

router = APIRouter(prefix="/admin", tags=["admin"])

_manager_only = require_role("manager")

_AUDIT_PATH = Path(os.environ.get("AUDIT_LOG_PATH", str(REPO_ROOT / "data" / "audit.jsonl")))

_AUDIT_READ_CAP = 50_000


def _read_jsonl_tail(path: Path, max_lines: int = _AUDIT_READ_CAP) -> list[dict]:
    """Read at most max_lines recent entries from a JSONL file via a rolling deque.

    Prevents OOM on large files by never loading more than max_lines lines.
    """
    entries: list[dict] = []
    with open(path, encoding="utf-8") as f:
        raw_lines = deque(f, maxlen=max_lines)
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


# Serialises the read-modify-write of a JSONL file within this process so two
# concurrent label edits cannot interleave. (Cross-process safety relies on the
# atomic replace below; queue labelling is a rare, single-admin operation.)
_jsonl_rewrite_lock = threading.Lock()


def _atomic_write_lines(path: Path, lines: list[str]) -> None:
    """Replace `path` with `lines` atomically.

    Writes to a temp file in the same directory, fsyncs, then os.replace()s it —
    so a concurrent reader (or a crash mid-write) sees either the complete old
    file or the complete new one, never a truncated/corrupt file. os.replace is
    atomic on POSIX and Windows when both paths are on the same filesystem.
    """
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        # Never leak the temp file if anything goes wrong before the replace.
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# ── User management ───────────────────────────────────────────────────────────


@router.get("/users", response_model=list[UserRecord])
def list_all_users(
    _: dict = Depends(_manager_only),
) -> list[UserRecord]:
    """List all users (active and inactive). Manager only."""
    rows = list_users()
    return [UserRecord(**r) for r in rows]


@router.post("/users", response_model=UserRecord, status_code=status.HTTP_201_CREATED)
def create_new_user(
    body: UserCreate,
    _: dict = Depends(_manager_only),
) -> UserRecord:
    """Create a new user. Manager only."""
    from src.api.auth import hash_password

    try:
        user = create_user(body.username, hash_password(body.password), body.role)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    return UserRecord(**user)


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def deactivate(
    user_id: int,
    _: dict = Depends(_manager_only),
) -> None:
    """Soft-delete a user (sets is_active=0). Manager only."""
    if not deactivate_user(user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"User {user_id} not found"
        )


# ── Audit log ─────────────────────────────────────────────────────────────────


@router.get("/audit")
def get_audit_log(
    response: Response,
    limit: int = Query(default=50, ge=1, le=500, description="Page size"),
    offset: int = Query(default=0, ge=0, description="Most-recent-first entries to skip"),
    role: str | None = Query(default=None, description="Filter by role"),
    fault_type: str | None = Query(default=None, description="Filter by fault_type"),
    endpoint: str | None = Query(
        default=None, description="Filter by endpoint (/predict or /diagnose)"
    ),
    _: dict = Depends(_manager_only),
) -> list[dict]:
    """Return a page of audit log entries (newest first) with optional filters.

    Pagination: `limit`/`offset`. The total matching count (before paging) is
    returned in the `X-Total-Count` response header. Manager only.
    """
    if not _AUDIT_PATH.exists():
        response.headers["X-Total-Count"] = "0"
        return []

    all_entries = _read_jsonl_tail(_AUDIT_PATH)
    entries = [
        e
        for e in all_entries
        if (not role or e.get("role") == role)
        and (not fault_type or e.get("fault_type") == fault_type)
        and (not endpoint or e.get("endpoint") == endpoint)
    ]
    response.headers["X-Total-Count"] = str(len(entries))
    # Newest first, then apply the page window.
    return entries[::-1][offset : offset + limit]


# ── Dashboard stats ───────────────────────────────────────────────────────────


@router.get("/stats")
def get_stats(
    days: int = Query(default=7, ge=1, le=90, description="Look-back window in days"),
    _: dict = Depends(_manager_only),
) -> dict:
    """Aggregate daily request counts, fault distribution, and latency from audit log.

    Manager only. Returns totals for the last N days.
    """
    if not _AUDIT_PATH.exists():
        return {
            "window_days": days,
            "total_requests": 0,
            "daily_counts": {},
            "fault_distribution": {},
            "avg_latency_ms": None,
            "p95_latency_ms": None,
        }

    cutoff = datetime.now(timezone.utc).timestamp() - (days * 86400)
    daily_counts: dict[str, int] = defaultdict(int)
    fault_counts: dict[str, int] = defaultdict(int)
    latencies: list[float] = []

    for entry in _read_jsonl_tail(_AUDIT_PATH):
        ts_str = entry.get("timestamp", "")
        try:
            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
        except (ValueError, AttributeError):
            continue

        if ts < cutoff:
            continue

        daily_counts[ts_str[:10]] += 1

        fault_type = entry.get("fault_type")
        if fault_type:
            fault_counts[fault_type] += 1

        lat = entry.get("latency_ms")
        if isinstance(lat, (int, float)):
            latencies.append(float(lat))

    total = sum(daily_counts.values())
    avg_lat = round(sum(latencies) / len(latencies), 1) if latencies else None
    p95_lat = None
    if len(latencies) >= 20:
        p95_lat = round(sorted(latencies)[int(len(latencies) * 0.95)], 1)

    return {
        "window_days": days,
        "total_requests": total,
        "daily_counts": dict(sorted(daily_counts.items())),
        "fault_distribution": dict(sorted(fault_counts.items(), key=lambda x: -x[1])),
        "avg_latency_ms": avg_lat,
        "p95_latency_ms": p95_lat,
    }


# ── Severity trend ────────────────────────────────────────────────────────────


@router.get("/trends")
def get_severity_trends(
    fault_type: str = Query(..., description="Fault type to plot (Compression, Fuel, Intake)"),
    window: int = Query(default=7, ge=1, le=90, description="Look-back window in days"),
    _: dict = Depends(_manager_only),
) -> dict:
    """Return severity time series for a fault type from the audit log. Manager only."""
    if not _AUDIT_PATH.exists():
        return {"fault_type": fault_type, "window_days": window, "data_points": []}

    cutoff = datetime.now(timezone.utc).timestamp() - (window * 86400)
    data_points: list[dict] = []

    for entry in _read_jsonl_tail(_AUDIT_PATH):
        if entry.get("fault_type") != fault_type:
            continue
        ts_str = entry.get("timestamp", "")
        try:
            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
        except (ValueError, AttributeError):
            continue
        if ts < cutoff:
            continue
        severity = entry.get("severity")
        if severity is not None:
            data_points.append({"timestamp": ts_str, "severity": severity})

    data_points.sort(key=lambda x: x["timestamp"])
    return {"fault_type": fault_type, "window_days": window, "data_points": data_points}


# ── Feedback ──────────────────────────────────────────────────────────────────

_FEEDBACK_PATH = Path(
    os.environ.get("FEEDBACK_LOG_PATH", str(REPO_ROOT / "data" / "feedback.jsonl"))
)


@router.get("/feedback")
def get_feedback(
    response: Response,
    limit: int = Query(default=50, ge=1, le=500, description="Page size"),
    offset: int = Query(default=0, ge=0, description="Most-recent-first records to skip"),
    _: dict = Depends(_manager_only),
) -> dict:
    """Return a page of feedback records (newest first) and the rolling NPS score.

    NPS/promoters/detractors are computed over the retained records; only
    `records` is paged. Total count is in `X-Total-Count`. Manager only.
    """
    if not _FEEDBACK_PATH.exists():
        response.headers["X-Total-Count"] = "0"
        return {"nps": None, "total": 0, "records": [], "limit": limit, "offset": offset}

    # Bounded read (rolling tail) so a large feedback log cannot OOM the process.
    records = _read_jsonl_tail(_FEEDBACK_PATH)
    total = len(records)
    promoters = sum(1 for r in records if r.get("rating") == 1)
    detractors = sum(1 for r in records if r.get("rating") == -1)
    nps = round((promoters - detractors) / total * 100, 1) if total else None

    response.headers["X-Total-Count"] = str(total)
    return {
        "nps": nps,
        "total": total,
        "promoters": promoters,
        "detractors": detractors,
        "limit": limit,
        "offset": offset,
        "records": records[::-1][offset : offset + limit],
    }


# ── Active learning uncertain queue ──────────────────────────────────────────

_UNCERTAIN_PATH = Path(
    os.environ.get("UNCERTAIN_QUEUE_PATH", str(REPO_ROOT / "data" / "uncertain_queue.jsonl"))
)


@router.get("/uncertain", response_model=list[UncertainSample])
def get_uncertain_queue(
    response: Response,
    unlabelled_only: bool = Query(
        default=True, description="Return only samples without corrected_label"
    ),
    limit: int = Query(default=50, ge=1, le=500, description="Page size"),
    offset: int = Query(default=0, ge=0, description="Entries to skip (FIFO order)"),
    _: dict = Depends(_manager_only),
) -> list[UncertainSample]:
    """Return a page of low-confidence predictions pending human review.

    The queue is FIFO (oldest first) so reviewers work the backlog in order.
    Total count is in `X-Total-Count`. Manager only.
    """
    if not _UNCERTAIN_PATH.exists():
        response.headers["X-Total-Count"] = "0"
        return []
    # Bounded read (rolling tail) so a large queue cannot OOM the process; file
    # order is preserved, so paging stays FIFO.
    samples = [
        s
        for s in _read_jsonl_tail(_UNCERTAIN_PATH)
        if not (unlabelled_only and s.get("corrected_label") is not None)
    ]
    response.headers["X-Total-Count"] = str(len(samples))
    return [UncertainSample(**s) for s in samples[offset : offset + limit]]


@router.post("/uncertain/{sample_id}/label", response_model=UncertainSample)
def label_uncertain_sample(
    sample_id: str,
    body: LabelCorrection,
    _: dict = Depends(_manager_only),
) -> UncertainSample:
    """Assign a corrected label to an uncertain sample. Manager only."""
    from src.data.constants import FAULT_LABEL_MAP

    valid_labels = set(FAULT_LABEL_MAP.values())
    if body.corrected_label not in valid_labels:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid label '{body.corrected_label}'. Must be one of {sorted(valid_labels)}",
        )
    if not _UNCERTAIN_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No uncertain queue found"
        )

    # Read-modify-write under a lock and replace the file atomically, so a
    # concurrent append from /predict or /diagnose cannot corrupt the queue and a
    # crash mid-write cannot truncate it. The full file is read (never the capped
    # tail) so rewriting preserves every existing entry.
    updated: UncertainSample | None = None
    updated_lines: list[str] = []

    with _jsonl_rewrite_lock:
        with open(_UNCERTAIN_PATH, encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    updated_lines.append(line)
                    continue
                try:
                    s = json.loads(stripped)
                except json.JSONDecodeError:
                    updated_lines.append(line)
                    continue
                if s.get("id") == sample_id:
                    s["corrected_label"] = body.corrected_label
                    updated = UncertainSample(**s)
                    updated_lines.append(json.dumps(s) + "\n")
                else:
                    updated_lines.append(line)

        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=f"Sample '{sample_id}' not found"
            )

        _atomic_write_lines(_UNCERTAIN_PATH, updated_lines)

    return updated


# ── Model versioning ──────────────────────────────────────────────────────────

_MANIFEST_PATH = Path(__file__).parent.parent / "ml" / "models" / "manifest.json"


def _load_manifest() -> dict:
    if not _MANIFEST_PATH.exists():
        return {"active": "v1", "versions": {}, "candidate": None}
    with open(_MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


def _save_manifest(manifest: dict) -> None:
    with open(_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


@router.get("/model/versions")
def get_model_versions(_: dict = Depends(_manager_only)) -> dict:
    """Return the model version manifest. Manager only."""
    return _load_manifest()


@router.post("/model/activate")
def activate_model_version(
    body: dict = Body(..., examples=[{"version": "v1"}]),
    _: dict = Depends(_manager_only),
) -> dict:
    """Swap the active model version in the manifest. Takes effect on next server restart. Manager only."""
    version = body.get("version")
    if not version:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="'version' field required"
        )
    manifest = _load_manifest()
    if version not in manifest.get("versions", {}):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Version '{version}' not in manifest. Available: {list(manifest.get('versions', {}).keys())}",
        )
    manifest["active"] = version
    _save_manifest(manifest)
    return {
        "active": version,
        "message": "Manifest updated. Restart the server to load the new version.",
    }


@router.get("/model/compare")
def compare_model_versions(
    days: int = Query(default=7, ge=1, le=90),
    _: dict = Depends(_manager_only),
) -> dict:
    """Compare per-version audit stats (count, avg confidence, p95 latency). Manager only."""
    if not _AUDIT_PATH.exists():
        return {"window_days": days, "versions": {}}

    cutoff = datetime.now(timezone.utc).timestamp() - (days * 86400)
    version_data: dict[str, dict] = defaultdict(
        lambda: {"count": 0, "confidences": [], "latencies": []}
    )

    for entry in _read_jsonl_tail(_AUDIT_PATH):
        ts_str = entry.get("timestamp", "")
        try:
            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
        except (ValueError, AttributeError):
            continue
        if ts < cutoff:
            continue
        mv = entry.get("model_version", "unknown")
        version_data[mv]["count"] += 1
        conf = entry.get("confidence")
        if isinstance(conf, (int, float)):
            version_data[mv]["confidences"].append(float(conf))
        lat = entry.get("latency_ms")
        if isinstance(lat, (int, float)):
            version_data[mv]["latencies"].append(float(lat))

    result: dict[str, dict] = {}
    for mv, data in version_data.items():
        lats = sorted(data["latencies"])
        confs = data["confidences"]
        result[mv] = {
            "count": data["count"],
            "avg_confidence": round(sum(confs) / len(confs), 4) if confs else None,
            "avg_latency_ms": round(sum(lats) / len(lats), 1) if lats else None,
            "p95_latency_ms": round(lats[int(len(lats) * 0.95)], 1) if len(lats) >= 20 else None,
        }

    return {"window_days": days, "versions": result}
