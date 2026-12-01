"""Runtime guards shared by every entry point: offline enforcement, determinism, device, hashing."""
from __future__ import annotations

import hashlib
import json
import os
import random
import socket
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_NETWORK_GUARD_INSTALLED = False


class NetworkBlockedError(RuntimeError):
    """Raised when code inside the run path tries to open a network connection."""


def enforce_offline() -> None:
    """Make any hidden network call fail loudly.

    Sets the Hugging Face offline switches and replaces socket connect functions with ones
    that raise NetworkBlockedError. Only scripts/fetch_data.py and scripts/download_model.py
    are allowed to use the network; they never call this.
    """
    global _NETWORK_GUARD_INSTALLED
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if _NETWORK_GUARD_INSTALLED:
        return

    def _blocked(*args, **kwargs):
        raise NetworkBlockedError(f"network access attempted inside the offline run path: {args[1:] if len(args) > 1 else args}")

    def _blocked_create_connection(address, *args, **kwargs):
        raise NetworkBlockedError(f"network access attempted inside the offline run path: {address}")

    socket.socket.connect = _blocked  # type: ignore[method-assign]
    socket.socket.connect_ex = _blocked  # type: ignore[method-assign]
    socket.create_connection = _blocked_create_connection  # type: ignore[assignment]
    _NETWORK_GUARD_INSTALLED = True


def network_guard_installed() -> bool:
    return _NETWORK_GUARD_INSTALLED


def set_determinism(seed: int, num_threads: int) -> None:
    """Seed Python, NumPy and torch; force deterministic torch algorithms; fix thread count."""
    import numpy as np

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_num_threads(int(num_threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # can only be set once per process
    except ImportError:  # torch is optional for the model-free paths
        pass


def resolve_device(device: str) -> str:
    """The graded path is CPU only. Any other value warns and falls back to cpu."""
    if device is None or str(device).lower() == "cpu":
        return "cpu"
    warnings.warn(f"--device {device!r} is not supported in this CPU-only project; falling back to 'cpu'.")
    return "cpu"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def write_json(path: str | Path, obj, indent: int = 2) -> None:
    """Write JSON with sorted keys and LF newlines (stable bytes => stable hashes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=indent, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def write_jsonl(path: str | Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(canonical_json(r) + "\n" for r in rows).encode("utf-8"))


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def rel(path: str | Path) -> str:
    """Repo-relative POSIX path when possible (for receipts and traces)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p
