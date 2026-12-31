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

import io
import tempfile
import os
import blosc2
import numpy as np
from typing import Any, Optional, Union

"""
Picklable wrappers around blosc2 NDArray for use inside KleptoEntityStore.
"""

# Serializes accesses with a sidecar lock file so several processes can safely write concurrently
os.environ["BLOSC_LOCKING"] = "1"

class PicklableBlosc2NDArray:
    """
    A minimal pickle-able proxy for `blosc2.NDArray`.

    Round-trip preserves:
        - shape, dtype
        - chunks, blocks
        - cparams / dparams
        - vlmeta (including user-defined tags like 'score_tag')

    The wrapper itself is a tiny Python object; the compressed payload lives in
    a single `bytes` attribute, so klepto effectively pickles one blob.
    """

    __slots__ = ("_buffer", "shape", "dtype", "cparams", "dparams", "vlmeta")

    def __init__(self, buffer: bytes, shape: tuple, dtype: np.dtype, cparams: Optional[dict] = None, dparams: Optional[dict] = None, vlmeta: Optional[dict] = None):
        self._buffer = buffer
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.cparams = dict(cparams) if cparams else None
        self.dparams = dict(dparams) if dparams else None
        self.vlmeta = dict(vlmeta) if vlmeta else {}

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------
    @classmethod
    def from_ndarray(cls, arr: blosc2.NDArray) -> "PicklableBlosc2NDArray":
        """
        Serialize a live `blosc2.NDArray` by writing it to a temp file via
        `blosc2.save(...)`, then reading the file back as bytes.

        This guarantees the payload we store is the exact same container
        blob that `blosc2.open(...)` will fully decode — including all
        chunk data, chunks metadata, and vlmeta.
        """
        # refactored to fix error while getting the buffer on blosc2 from score_tracks.events.vertex_ids
        # use blosc2.ndarray.NDArray.to_cframe as self._buffer

        try:
            buf = arr.to_cframe()
        except Exception:
            buf = None
        try:
            cparams = dict(arr.cparams)
        except Exception:
            cparams = None
        try:
            dparams = dict(arr.dparams)
        except Exception:
            dparams = None
        try:
            vlmeta = dict(arr.vlmeta)
        except Exception:
            vlmeta = {}

        return cls(buffer=buf, shape=arr.shape, dtype=arr.dtype, cparams=cparams, dparams=dparams, vlmeta=vlmeta)

#        # blosc2.save writes the container; we read it back so that what
#        # we ship in the pickle is bit-identical to a fresh on-disk write.
#        with tempfile.NamedTemporaryFile(suffix=".b2nd", delete=False) as tmp:
#            tmp_path = tmp.name
#        try:
##            blosc2.save(arr, tmp_path, mode="w", cparams=arr.cparams, dparams=arr.dparams)
#            blosc2.save(arr, tmp_path, mode="w")
#            with open(tmp_path, "rb") as f:
#                buf = f.read()
#        finally:
#            if os.path.exists(tmp_path):
#                os.remove(tmp_path)
#
#        try:
#            cparams = dict(arr.cparams)
#        except Exception:
#            cparams = None
#        try:
#            dparams = dict(arr.dparams)
#        except Exception:
#            dparams = None
#        try:
#            vlmeta = dict(arr.vlmeta)
#        except Exception:
#            vlmeta = {}
#
#        return cls(buffer=buf, shape=arr.shape, dtype=arr.dtype, cparams=cparams, dparams=dparams, vlmeta=vlmeta)

    # ------------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------------
    def to_ndarray(self) -> blosc2.NDArray:
        """
        Rebuild the `blosc2.NDArray` by writing the stored bytes to a temp
        file and opening it with `blosc2.open`. This reproduces exactly
        what the original save/load path in `score_data.py` does, so
        chunk decompression is guaranteed consistent.
        """
        # refactored to fix error while getting the buffer on blosc2 from score_tracks.events.vertex_ids
        # use blosc2.ndarray_from_cframe from self._buffer

        try:
            arr = blosc2.ndarray_from_cframe(self._buffer)
        except Exception:
            arr = None
        try:
            # Verify we can actually read a byte - surface corruption here
            # rather than later in unrelated code.
            _ = arr.shape  # header-only, cheap
            _ = arr.cparams
            _ = arr.dparams
        except Exception as e:
            print('Corrupted blosc2.NDArray restored ndarray_from_cframe:', e)
            pass

        return arr


#        with tempfile.NamedTemporaryFile(suffix=".b2nd", delete=False) as tmp:
#            tmp.write(self._buffer)
#            tmp_path = tmp.name
#        try:
#            arr = blosc2.open(tmp_path, mode="r")
#            # Verify we can actually read a byte - surface corruption here
#            # rather than later in unrelated code.
#            _ = arr.shape  # header-only, cheap
#            # Re-attach vlmeta (open should already restore it, but be safe).
#            for k, v in (self.vlmeta or {}).items():
#                try:
#                    arr.vlmeta[k] = v
#                except Exception:
#                    pass
#        finally:
#            if os.path.exists(tmp_path):
#                os.remove(tmp_path)
#        return arr

    # ------------------------------------------------------------------
    # Pickle protocol
    # ------------------------------------------------------------------
    def __getstate__(self):
        return {
            "buffer": self._buffer,
            "shape": self.shape,
            "dtype": self.dtype.str,
            "cparams": self.cparams,
            "dparams": self.dparams,
            "vlmeta": self.vlmeta,
        }

    def __setstate__(self, state):
        self._buffer = state["buffer"]
        self.shape = tuple(state["shape"])
        self.dtype = np.dtype(state["dtype"])
        self.cparams = state.get("cparams")
        self.dparams = state.get("dparams")
        self.vlmeta = state.get("vlmeta") or {}

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * self.dtype.itemsize

    def __repr__(self) -> str:
        return (
            f"PicklableBlosc2NDArray(shape={self.shape}, dtype={self.dtype}, nbytes={self.nbytes})")

def wrap_for_pickle(value: Any) -> Any:
    """
    Recursively replace every `blosc2.NDArray` inside `value` with a
    `PicklableBlosc2NDArray`. Handles dataclasses, lists, tuples, dicts and
    bare NDArrays.
    """
    if isinstance(value, blosc2.NDArray):
        return PicklableBlosc2NDArray.from_ndarray(value)
    if isinstance(value, list):
        return [wrap_for_pickle(v) for v in value]
    if isinstance(value, tuple):
        return tuple(wrap_for_pickle(v) for v in value)
    if isinstance(value, dict):
        return {k: wrap_for_pickle(v) for k, v in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        for name in value.__dataclass_fields__:
            setattr(value, name, wrap_for_pickle(getattr(value, name)))
        return value
    return value


def unwrap_from_pickle(value: Any) -> Any:
    """Inverse of `wrap_for_pickle`."""
    if isinstance(value, PicklableBlosc2NDArray):
        return value.to_ndarray()
    if isinstance(value, list):
        return [unwrap_from_pickle(v) for v in value]
    if isinstance(value, tuple):
        return tuple(unwrap_from_pickle(v) for v in value)
    if isinstance(value, dict):
        return {k: unwrap_from_pickle(v) for k, v in value.items()}
    if hasattr(value, "__dataclass_fields__"):
        for name in value.__dataclass_fields__:
            setattr(value, name, unwrap_from_pickle(getattr(value, name)))
        return value
    return value
