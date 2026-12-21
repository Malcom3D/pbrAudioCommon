# Copyright (C) 2025 Malcom3D <malcom3d.gpl@gmail.com>
#
# This file is part of pbrAudio.
#
# pbrAudio is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# pbrAudio is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with pbrAudio.  If not, see <https://www.gnu.org/licenses/>.
# SPDX-License-Identifier: GPL-3.0-or-later

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

# Tunables
_DEFAULT_CHUNK_SIZE = 1 << 20          # 1 MiB content-addressed chunks
_DEFAULT_LRU_BYTES = 256 << 20          # 256 MiB decoded-dict LRU
_DEFAULT_MAX_PAYLOAD_BYTES = 1 << 30    # 1 GiB hard cap per subgroup write
_INTERN_MAX_LEN = 80                    # only intern short strings (same as your snippet)

_KEY = Union[str, int]
_VALUE = Union[str, int, float, bool, None]
_PAYLOAD = Dict[_KEY, List[_VALUE]]

def _deduplicate_keys(items: Iterable[Tuple[Any, Any]]) -> Dict[Any, Any]:
    return dict((sys.intern(str(k)) if isinstance(k, str) else k, v) for k, v in items)

def _deduplicate_strings(items: Iterable[Tuple[Any, Any]]) -> Dict[Any, Any]:
    """Intern keys and (short) string values; lists of strings are interned too."""
    out: Dict[Any, Any] = {}
    for k, v in items:
        if isinstance(k, str):
            kk: Any = sys.intern(k)
        else:
            kk = k
        if isinstance(v, list):
            out[kk] = [
                sys.intern(s) if isinstance(s, str) and len(s) < _INTERN_MAX_LEN else s
                for s in v
            ]
        elif isinstance(v, str):
            out[kk] = sys.intern(v) if len(v) < _INTERN_MAX_LEN else v
        else:
            out[kk] = v
    return out
    
def _estimate_payload_bytes(payload: _PAYLOAD) -> int:
    """Cheap approximation; good enough for LRU accounting."""
    total = 0
    for k, v in payload.items():
        total += 64 + (len(k) if isinstance(k, str) else 8)
        for item in v:
            if isinstance(item, str):
                total += 64 + len(item)
            else:
                total += 16
    return total
        
def _canonicalise_payload(payload: Dict[Any, Any]) -> _PAYLOAD:
    """Validate + normalise a user payload into the canonical form."""
    if not isinstance(payload, dict):
        raise TypeError(f"payload must be dict, got {type(payload).__name__}")
    out: Dict[Any, List[_VALUE]] = {}
    for k, v in payload.items():
        if not isinstance(k, (str, int)):
            raise TypeError(f"payload key must be str|int, got {type(k).__name__}")
        k = sys.intern(k) if isinstance(k, str) else k
        if not isinstance(v, list):
            raise TypeError(f"payload[{k!r}] must be list, got {type(v).__name__}")
        clean: List[_VALUE] = []
        for item in v:
            if isinstance(item, str):
                clean.append(sys.intern(item) if len(item) < _INTERN_MAX_LEN else item)
            elif isinstance(item, (int, float, bool)) or item is None:
                clean.append(item)
            else:
                raise TypeError(
                    f"payload[{k!r}] element must be str|int|float|bool|None, "
                    f"got {type(item).__name__}"
                )
        out[k] = clean
    return out

# Chunk store (content-addressed, lessfs-style)
class _ChunkStore:
    """Content-addressed chunk store. Write-once, read-many."""

    def __init__(self, root: Path, chunk_size: int = _DEFAULT_CHUNK_SIZE):
        self.root = root / "chunks"
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self._lock = threading.RLock()
        self._known: set[str] = set()       # chunk ids known to exist on disk
        self._stats = {"chunks_written": 0, "chunks_deduped": 0, "chunks_read": 0}

    def _path(self, digest: str) -> Path:
        return self.root / digest[:2] / digest

    def write_chunks(self, payload: bytes) -> List[str]:
        """Split payload into chunks, write only unseen ones. Return chunk ids."""
        ids: List[str] = []
        for i in range(0, len(payload), self.chunk_size):
            chunk = payload[i : i + self.chunk_size]
            digest = hashlib.sha256(chunk).hexdigest()
            ids.append(digest)
            if digest in self._known:
                self._stats["chunks_deduped"] += 1
                continue
            path = self._path(digest)
            if path.exists():
                self._known.add(digest)
                self._stats["chunks_deduped"] += 1
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}.{threading.get_ident()}")
            with open(tmp, "wb") as f:
                f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            self._known.add(digest)
            self._stats["chunks_written"] += 1
        return ids

    def read_chunks(self, ids: List[str]) -> bytes:
        parts: List[bytes] = []
        for digest in ids:
            path = self._path(digest)
            with open(path, "rb") as f:
                parts.append(f.read())
            self._stats["chunks_read"] += 1
        return b"".join(parts)

    def exists(self, digest: str) -> bool:
        return digest in self._known or self._path(digest).exists()

    def stats(self) -> Dict[str, int]:
        return dict(self._stats)

# Manifest (per group hash)
@dataclass      
class _ManifestEntry:
    chunks: List[str]
    size: int   
    n_items: int
    mtime: float
    version: int = 1
            
    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunks": self.chunks,
            "size": self.size,
            "n_items": self.n_items,
            "mtime": self.mtime,
            "version": self.version,
        }
            
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "_ManifestEntry":
        return cls(
            chunks=list(d["chunks"]),
            size=int(d["size"]),
            n_items=int(d.get("n_items", 0)),
            mtime=float(d.get("mtime", 0.0)),
            version=int(d.get("version", 1)),
        )

class _Manifest:
    """Per-group manifest: subgroup_name -> _ManifestEntry. Thread-safe."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self._entries: Dict[str, _ManifestEntry] = {}
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self._entries = {
                    k: _ManifestEntry.from_dict(v) for k, v in raw.items()
                }
            except Exception:
                self._entries = {}
        self._loaded = True

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + f".tmp{os.getpid()}")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(
                {k: v.to_dict() for k, v in self._entries.items()},
                f,
                separators=(",", ":"),
                sort_keys=True,
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def get(self, subgroup: str) -> Optional[_ManifestEntry]:
        with self._lock:
            self._load()
            return self._entries.get(subgroup)

    def put(self, subgroup: str, entry: _ManifestEntry) -> None:
        with self._lock:
            self._load()
            self._entries[subgroup] = entry
            self._save()

    def delete(self, subgroup: str) -> bool:
        with self._lock:
            self._load()
            if subgroup in self._entries:
                del self._entries[subgroup]
                self._save()
                return True
            return False

    def list_subgroups(self) -> List[str]:
        with self._lock:
            self._load()
            return sorted(self._entries.keys())

# LRU decoded-dict cache
class _PayloadLRU:
    """Byte-bounded LRU of decoded payloads, keyed by (hash, subgroup)."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self._lock = threading.RLock()
        self._items: "OrderedDict[Tuple[str, str], Tuple[_PAYLOAD, int]]" = OrderedDict()
        self._bytes = 0

    def get(self, key: Tuple[str, str]) -> Optional[_PAYLOAD]:
        with self._lock:
            hit = self._items.get(key)
            if hit is None:
                return None
            self._items.move_to_end(key)
            return hit[0] 

    def put(self, key: Tuple[str, str], payload: _PAYLOAD) -> None:
        size = _estimate_payload_bytes(payload)
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= old[1]
            self._items[key] = (payload, size)
            self._bytes += size
            self._evict()

    def _evict(self) -> None:
        while self._bytes > self.max_bytes and self._items:
            _, (_, sz) = self._items.popitem(last=False)
            self._bytes -= sz

    def invalidate(self, key: Tuple[str, str]) -> None:
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= old[1]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"entries": len(self._items), "bytes": self._bytes}
