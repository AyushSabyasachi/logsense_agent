"""
ingestion/parser.py
Parse Django, Celery, Docker, Redis logs into structured LogChunk objects.
Tracebacks are kept together with their triggering error line.
"""
from __future__ import annotations
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class LogChunk:
    chunk_id: str
    source: str          # django | celery | docker | redis
    level: str           # ERROR | WARNING | INFO | DEBUG | UNKNOWN
    timestamp: Optional[str]
    text: str            # full raw text of this chunk (may span many lines)
    summary: str         # first line / headline of the chunk


# ── Source auto-detection ──────────────────────────────────────────────────────

SOURCE_HINTS = {
    "django":  ["django", "gunicorn", "wsgi", "api"],
    "celery":  ["celery", "worker", "beat"],
    "docker":  ["docker", "container"],
    "redis":   ["redis"],
}

def auto_detect_source(filename: str) -> str:
    name = filename.lower()
    for source, hints in SOURCE_HINTS.items():
        if any(h in name for h in hints):
            return source
    return "unknown"


# ── Level detection ────────────────────────────────────────────────────────────

_LEVEL_RE = re.compile(
    r"\b(ERROR|CRITICAL|WARNING|WARN|INFO|DEBUG)\b", re.IGNORECASE
)

def detect_level(text: str) -> str:
    m = _LEVEL_RE.search(text)
    if not m:
        lower = text.lower()
        if any(w in lower for w in ("error", "exception", "traceback", "fatal", "fail")):
            return "ERROR"
        if any(w in lower for w in ("warn", "slow", "timeout", "threshold")):
            return "WARNING"
        return "INFO"
    raw = m.group(1).upper()
    return "ERROR" if raw == "CRITICAL" else ("WARNING" if raw == "WARN" else raw)


# ── Event-start detection per source ──────────────────────────────────────────

# Patterns that mark the start of a NEW log event (i.e., have a timestamp)
_DJANGO_START  = re.compile(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}")
_CELERY_START  = re.compile(r"^\[?\d{4}-\d{2}-\d{2}")
_DOCKER_START  = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
_REDIS_START   = re.compile(r"^\d+:[MSC]\s+\d{2}\s+\w+")

_START_RE: dict[str, re.Pattern] = {
    "django": _DJANGO_START,
    "celery": _CELERY_START,
    "docker": _DOCKER_START,
    "redis":  _REDIS_START,
}

def _is_new_event(line: str, source: str) -> bool:
    pat = _START_RE.get(source)
    return bool(pat and pat.match(line.strip()))


# ── Timestamp extraction ───────────────────────────────────────────────────────

_TS_PATTERNS = [
    re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})"),  # ISO-ish
    re.compile(r"(\d{2}\s+\w{3}\s+\d{4}\s+\d{2}:\d{2}:\d{2})"),  # Redis style
]

def extract_timestamp(line: str) -> Optional[str]:
    for pat in _TS_PATTERNS:
        m = pat.search(line)
        if m:
            return m.group(1)
    return None


# ── Core chunker ──────────────────────────────────────────────────────────────

def chunk_log_file(path: str | Path, source: Optional[str] = None) -> List[LogChunk]:
    """
    Read a log file and split it into LogChunk objects.
    Lines belonging to a traceback / continuation are merged with their header.
    """
    path = Path(path)
    if source is None:
        source = auto_detect_source(path.name)

    try:
        content = path.read_text(errors="replace")
    except OSError as exc:
        raise RuntimeError(f"Cannot read {path}: {exc}") from exc

    lines      = content.splitlines()
    events: list[list[str]] = []
    current: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if _is_new_event(stripped, source) and current:
            events.append(current)
            current = [stripped]
        else:
            current.append(stripped)

    if current:
        events.append(current)

    chunks: List[LogChunk] = []
    for event_lines in events:
        text      = "\n".join(event_lines)
        summary   = event_lines[0][:200]
        level     = detect_level(text)
        timestamp = extract_timestamp(summary)
        chunks.append(LogChunk(
            chunk_id  = str(uuid.uuid4()),
            source    = source,
            level     = level,
            timestamp = timestamp,
            text      = text,
            summary   = summary,
        ))

    return chunks


def load_log_directory(log_dir: str | Path) -> List[LogChunk]:
    """Load all .log files from a directory, auto-detecting their source."""
    log_dir = Path(log_dir)
    all_chunks: List[LogChunk] = []
    for log_file in sorted(log_dir.glob("*.log")):
        chunks = chunk_log_file(log_file)
        all_chunks.extend(chunks)
    return all_chunks
