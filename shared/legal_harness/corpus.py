"""Validate and fingerprint a local Lebench corpus without importing FAISS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from shared.evaluation.storage import file_hash, read_object


def require_corpus(directory) -> Path:
    directory = Path(directory).resolve()
    required = [directory / name for name in ("manifest.json", "index.faiss", "id_map.jsonl")]
    if any(not path.is_file() for path in required) or not list((directory / "data").glob("train-*.jsonl.gz")):
        raise FileNotFoundError(f"Local Lebench corpus snapshot missing or incomplete at {directory}")
    return directory


def corpus_manifest(directory: Path) -> dict:
    path = directory / "manifest.json"
    manifest = read_object(path.read_bytes(), str(path))
    if type(manifest.get("version")) is not int or manifest["version"] != 4 or manifest.get("vector_storage") != "faiss_only":
        raise ValueError("Expected a version-4, FAISS-only document corpus")
    for name in ("rows", "dimension", "shard_rows"):
        if type(manifest.get(name)) is not int or manifest[name] <= 0:
            raise ValueError(f"Corpus manifest {name} must be a positive integer")
    name = manifest.get("embedding_model")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Corpus manifest requires embedding_model")
    if not isinstance(manifest.get("query_prefix", "query: "), str):
        raise ValueError("Corpus manifest query_prefix must be text")
    return manifest


def shard_paths(directory: Path, manifest: dict) -> list[Path]:
    count = (manifest["rows"] + manifest["shard_rows"] - 1) // manifest["shard_rows"]
    paths = [directory / "data" / f"train-{index:05d}.jsonl.gz" for index in range(count)]
    if any(not path.is_file() for path in paths):
        raise ValueError("Corpus dataset shards are missing")
    return paths


def _signature(path: Path) -> tuple:
    status = path.stat()
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


@dataclass(frozen=True)
class CorpusSnapshot:
    directory: Path
    manifest: dict
    hashes: dict[str, str]
    signatures: dict[Path, tuple]

    @classmethod
    def inspect(cls, directory: Path) -> CorpusSnapshot:
        directory = require_corpus(directory)
        manifest_path = directory / "manifest.json"
        manifest_signature = _signature(manifest_path)
        manifest = corpus_manifest(directory)
        files = [manifest_path, directory / "index.faiss", directory / "id_map.jsonl",
                 *shard_paths(directory, manifest)]
        signatures = {path: _signature(path) for path in files}
        if signatures[manifest_path] != manifest_signature:
            raise ValueError("Corpus manifest changed during validation")
        hashes = {path.relative_to(directory).as_posix(): file_hash(path) for path in files}
        snapshot = cls(directory, manifest, hashes, signatures)
        snapshot.verify_unchanged()
        return snapshot

    def verify_unchanged(self) -> None:
        if any(_signature(path) != signature for path, signature in self.signatures.items()):
            raise ValueError("Corpus files changed during evaluation")
