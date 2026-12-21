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

import hashlib
import json
import os
import sys
import threading
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from .sts_common import *
#from .sts_common import _DEFAULT_CHUNK_SIZE, _DEFAULT_LRU_BYTES, _DEFAULT_MAX_PAYLOAD_BYTES
#from .sts_common import _ChunkStore, _ManifestEntry, _Manifest, _PayloadLRU, _deduplicate_strings, _canonicalise_payload

def get_shared_text_storage(root: Union[str, Path, None] = None, **kwargs) -> SharedTextStorage:
    """Convenience accessor for the singleton."""
    return SharedTextStorage(root, **kwargs)

def _resolve_root(cache_path: Union[str, Path, None]) -> Path:
    if cache_path is None:
        cache_path = os.environ.get("PBRAUDIO_CACHE_PATH", "./pbrAudioCache/")
    return Path(cache_path) / "shared_text_storage"

# A tiny type alias documenting the payload shape.
TextPayload = Dict[Union[str, int], List[Union[str, int, float, bool, None]]]

class SharedTextStorage:
    """
    Process-wide singleton shared text storage.

    API:
        store.write(group_hash, subgroup, payload) -> int   # bytes written
        store.read(group_hash, subgroup) -> Optional[dict]
        store.exists(group_hash, subgroup) -> bool
        store.delete(group_hash, subgroup) -> bool
        store.list_subgroups(group_hash) -> List[str]
        store.stats() -> dict
        store.flush() -> None
        store.clear_memory() -> None
    """

    _instance: Optional["SharedTextStorage"] = None
    _instance_lock = threading.Lock()

    # ---- singleton plumbing -------------------------------------------------
    def __new__(cls, root: Union[str, Path, None] = None, *args, **kwargs):
        if cls._instance is not None:
            return cls._instance
        with cls._instance_lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._initialised = False
                cls._instance = inst
        return cls._instance

    def __init__(
        self,
        root: Union[str, Path, None] = None,
        *,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
        lru_bytes: int = _DEFAULT_LRU_BYTES,
        max_payload_bytes: int = _DEFAULT_MAX_PAYLOAD_BYTES,
    ):
        if self._initialised:
            return
        self.root = _resolve_root(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.max_payload_bytes = max_payload_bytes

        self._chunks = _ChunkStore(self.root, chunk_size=chunk_size)
        self._lru = _PayloadLRU(lru_bytes)

        # one manifest per group hash, lazily created
        self._manifests: Dict[str, _Manifest] = {}
        self._manifests_lock = threading.RLock()

        # per-group write lock (manifest mutation is the critical section)
        self._group_locks: Dict[str, threading.RLock] = {}
        self._group_locks_lock = threading.RLock()

        # counters
        self._stats = {
            "writes": 0,
            "reads_hit_lru": 0,
            "reads_hit_disk": 0,
            "reads_miss": 0,
            "dedup_hits": 0,
        }
        self._stats_lock = threading.Lock()

        self._initialised = True

    # ---- internal helpers ---------------------------------------------------
    def _manifest_for(self, group_hash: str) -> _Manifest:
        with self._manifests_lock:
            m = self._manifests.get(group_hash)
            if m is None:
                path = self.root / "groups" / group_hash[:2] / group_hash / "manifest.json"
                m = _Manifest(path)
                self._manifests[group_hash] = m
            return m

    def _lock_for(self, group_hash: str) -> threading.RLock:
        with self._group_locks_lock:
            lk = self._group_locks.get(group_hash)
            if lk is None:
                lk = threading.RLock()
                self._group_locks[group_hash] = lk
            return lk

    def _bump(self, name: str) -> None:
        with self._stats_lock:
            self._stats[name] = self._stats.get(name, 0) + 1

    # ---- public API ---------------------------------------------------------
    def write(self, group_hash: str, subgroup: str, payload: Dict[Any, Any]) -> int:
        """
        Persist `payload` under (group_hash, subgroup).

        Returns the number of *new* bytes written to disk (0 if fully deduped).
        """
        if not group_hash or not isinstance(group_hash, str):
            raise ValueError("group_hash must be a non-empty str")
        if not subgroup or not isinstance(subgroup, str):
            raise ValueError("subgroup must be a non-empty str")

        canon = _canonicalise_payload(payload)
        blob = json.dumps(canon, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(blob) > self.max_payload_bytes:
            raise ValueError(
                f"payload size {len(blob)} exceeds max_payload_bytes={self.max_payload_bytes}"
            )

        with self._lock_for(group_hash):
            manifest = self._manifest_for(group_hash)
            before = self._chunks.stats()["chunks_written"]
            chunk_ids = self._chunks.write_chunks(blob)
            after = self._chunks.stats()["chunks_written"]
            new_bytes = after - before
            if new_bytes == 0:
                self._bump("dedup_hits")
            entry = _ManifestEntry(
                chunks=chunk_ids,
                size=len(blob),
                n_items=len(canon),
                mtime=time.time(),
            )
            manifest.put(subgroup, entry)

        self._lru.put((group_hash, subgroup), canon)
        self._bump("writes")
        return new_bytes

    def read(self, group_hash: str, subgroup: str) -> Optional[_PAYLOAD]:
        """Return the decoded payload, or None if not present."""
        if not group_hash or not subgroup:
            return None

        key = (group_hash, subgroup)
        hit = self._lru.get(key)
        if hit is not None:
            self._bump("reads_hit_lru")
            return hit

        manifest = self._manifest_for(group_hash)
        entry = manifest.get(subgroup)
        if entry is None:
            self._bump("reads_miss")
            return None

        blob = self._chunks.read_chunks(entry.chunks)
        payload = json.loads(blob.decode("utf-8"), object_pairs_hook=_deduplicate_strings)
        canon = _canonicalise_payload(payload)
        self._lru.put(key, canon)
        self._bump("reads_hit_disk")
        return canon

    def exists(self, group_hash: str, subgroup: str) -> bool:
        return self._manifest_for(group_hash).get(subgroup) is not None

    def delete(self, group_hash: str, subgroup: str) -> bool:
        with self._lock_for(group_hash):
            ok = self._manifest_for(group_hash).delete(subgroup)
        self._lru.invalidate((group_hash, subgroup))
        return ok

    def list_subgroups(self, group_hash: str) -> List[str]:
        return self._manifest_for(group_hash).list_subgroups()

    def list_groups(self) -> List[str]:
        groups_root = self.root / "groups"
        if not groups_root.exists():
            return []
        out: List[str] = []
        for prefix in groups_root.iterdir():
            if not prefix.is_dir():
                continue
            for g in prefix.iterdir():
                if g.is_dir():
                    out.append(g.name)
        return sorted(out)

    # ---- housekeeping -------------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        with self._stats_lock:
            user_stats = dict(self._stats)
        return {
            **user_stats,
            "chunks": self._chunks.stats(),
            "lru": self._lru.stats(),
            "root": str(self.root),
        }

    def flush(self) -> None:
        """No-op: writes are already fsynced + atomic. Kept for API symmetry."""
        return None

    def clear_memory(self) -> None:
        """Drop the in-RAM decoded-payload LRU (disk data is untouched)."""
        self._lru.clear()

    def gc(self) -> int:
        """
        Remove chunk files not referenced by any manifest.
        Returns number of chunk files removed. Not thread-safe with writers
        in other processes; run when quiescent.
        """
        referenced: set[str] = set()
        groups_root = self.root / "groups"
        for gdir in groups_root.glob("*/*"):
            mpath = gdir / "manifest.json"
            if not mpath.exists():
                continue
            try:
                with open(mpath, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                for entry in raw.values():
                    referenced.update(entry.get("chunks", []))
            except Exception:
                continue

        removed = 0
        for chunk_path in self.root.glob("chunks/*/*"):
            if chunk_path.name not in referenced:
                try:
                    chunk_path.unlink()
                    removed += 1
                except OSError:
                    pass
        # drop from in-memory known set
        self._chunks._known &= referenced
        return removed

    # ---- class-level convenience -------------------------------------------
    @classmethod
    def instance(cls, root: Union[str, Path, None] = None, **kwargs) -> "SharedTextStorage":
        return cls(root, **kwargs)
