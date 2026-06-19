import hashlib
import json
from pathlib import Path


REGISTRY_PATH = Path(__file__).resolve().parent / "ingestion_registry.json"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_registry() -> dict:
    if not REGISTRY_PATH.exists():
        return {}
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def save_registry(registry: dict) -> None:
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def registry_key(file_hash: str, vector_db: str) -> str:
    return f"{vector_db}:{file_hash}"


def find_ingestion(file_hash: str, vector_db: str) -> dict | None:
    return load_registry().get(registry_key(file_hash, vector_db))


def save_ingestion(file_hash: str, vector_db: str, result: dict, filename: str) -> None:
    registry = load_registry()
    registry[registry_key(file_hash, vector_db)] = {
        "filename": filename,
        "file_hash": file_hash,
        "vector_db": vector_db,
        "namespace": result["namespace"],
        "chunks": result["chunks"],
        "modality": result.get("modality", "unknown"),
    }
    save_registry(registry)
