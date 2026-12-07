from __future__ import annotations

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
from math import isfinite
from pathlib import Path
from uuid import uuid4

JOURNALS = ("generations.jsonl", "evaluations.jsonl", "errors.jsonl")
ARTIFACTS = (*JOURNALS, "config.json", "summary.json", "run.log", ".run.lock")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def strict_json(text: str):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"invalid JSON constant {value}")

    def finite_float(value):
        number = float(value)
        if not isfinite(number):
            raise ValueError("JSON number must be finite")
        return number

    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=invalid_constant, parse_float=finite_float)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_hash(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                             separators=(",", ":")).encode("ascii"))


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def implementation_hash(*packages: Path) -> str:
    hashes = {
        f"{package.name}/{path.relative_to(package).as_posix()}": file_hash(path)
        for package in (Path(__file__).resolve().parent, *packages)
        for path in package.rglob("*")
        if path.suffix in {".py", ".txt", ".json", ".md"} and path.is_file()
    }
    return canonical_hash(hashes)


def read_object(payload: bytes, location: str) -> dict:
    try:
        row = strict_json(payload.decode("utf-8"))
        if not isinstance(row, dict):
            raise ValueError("expected a JSON object")
        return row
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{location}: {exc}") from None


def jsonl_objects(payload: bytes, path: Path):
    for number, line in enumerate(BytesIO(payload), 1):
        yield number, read_object(line, f"{path}:{number}")


def read_hashed_jsonl(path: Path) -> tuple[list[dict], str]:
    payload = path.read_bytes()
    return [row for _, row in jsonl_objects(payload, path)], sha256(payload)


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _atomic_writer(path: Path):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8", errors="backslashreplace") as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, value: dict) -> None:
    with _atomic_writer(path) as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def _json_line(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def atomic_jsonl(path: Path, rows) -> None:
    with _atomic_writer(path) as handle:
        for row in rows:
            handle.write(_json_line(row))


def append_jsonl(path: Path, row: dict) -> None:
    # Workers share one event loop, so the append and fsync cannot interleave.
    with path.open("a", encoding="utf-8", errors="backslashreplace") as handle:
        handle.write(_json_line(row))
        handle.flush()
        os.fsync(handle.fileno())


def recover_jsonl(path: Path, logger) -> list[dict]:
    payload = path.read_bytes()
    if payload and not payload.endswith(b"\n"):
        offset = payload.rfind(b"\n") + 1
        tail = payload[offset:]
        try:
            read_object(tail, str(path))
        except ValueError:
            backup = path.with_name(f"{path.name}.torn-tail.{uuid4().hex}.bak")
            with backup.open("xb") as handle:
                handle.write(tail)
                handle.flush()
                os.fsync(handle.fileno())
            _sync_directory(path.parent)
            with path.open("r+b") as handle:
                handle.truncate(offset)
                os.fsync(handle.fileno())
            payload = payload[:offset]
            logger.warning("Recovered truncated JSONL tail. Backup=%s", backup.name)
        else:
            with path.open("ab") as handle:
                handle.write(b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            payload += b"\n"
    return [row for _, row in jsonl_objects(payload, path)]


@contextmanager
def run_lock(path: Path):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another process is writing this run: {path.parent}") from None
        yield


def prepare_run(config, *, protected: tuple[Path, ...] = (), extra_files: tuple[str, ...] = (),
                source_files: tuple[Path, ...] = ()) -> None:
    path = config.run_dir
    source_paths = [config.input_path, *source_files]
    generation_source = getattr(config, "generation_path", None)
    if generation_source is not None:
        source_paths += [generation_source, generation_source.with_name("config.json").resolve()]
    if any(source.is_relative_to(path.resolve()) for source in source_paths):
        raise ValueError("Input and source artifacts must be outside the destination run directory")
    input_folders = [config.benchmark_root / name / "input" for name in
                     ("MCQIssue", "LegalApplication", "LegalConclusion", "e2e", "RuleRecall")]
    input_folders.append(config.project_root / "input")
    if any(path.resolve().is_relative_to(folder.resolve()) for folder in (*input_folders, *protected)):
        raise ValueError("The run directory must be outside all input and corpus directories")
    if config.resume:
        if not path.is_dir() or path.is_symlink():
            raise ValueError(f"Resume requires an existing regular run directory: {path}")
        for name in (*ARTIFACTS, *extra_files):
            artifact = path / name
            if artifact.is_symlink() or (artifact.exists() and (not artifact.is_file() or artifact.stat().st_nlink != 1)):
                raise ValueError(f"Run artifact must be a regular file without links: {artifact}")
    else:
        try:
            path.mkdir(mode=0o700, parents=True)
        except FileExistsError:
            raise ValueError(f"Run already exists: {path}. Use RESUME=1 or a new RUN_ID") from None
