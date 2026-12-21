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

from .sts_common import _ChunkStore, _deduplicate_strings, _canonicalise_payload

class SharedTextStorageReader:
    """ 
    Read-only view over a shared text storage root.
    
    This is intentionally free of the singleton machinery so that any
    process (or even a plain script) can read cold-stored JSON payloads
    without importing/initialising the full storage class.

    Usage:
        r = SharedTextStorageReader("/path/to/shared_text_storage")
        payload = r.read("7ec11f...", "ModalModel")
    """
        
    def __init__(self, root: Union[str, Path]):
        self.root = Path(root)
        self._chunks = _ChunkStore(self.root)  # read-only use of path helpers

    def _group_dir(self, group_hash: str) -> Path:
        return self.root / "groups" / group_hash[:2] / group_hash

    def read(self, group_hash: str, subgroup: str) -> Optional[_PAYLOAD]:
        manifest_path = self._group_dir(group_hash) / "manifest.json"
        if not manifest_path.exists():
            return None
        with open(manifest_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        entry = raw.get(subgroup)
        if entry is None:
            return None
        blob = self._chunks.read_chunks(entry["chunks"])
        payload = json.loads(blob.decode("utf-8"), object_pairs_hook=_deduplicate_strings)
        return _canonicalise_payload(payload)

    def list_subgroups(self, group_hash: str) -> List[str]:
        manifest_path = self._group_dir(group_hash) / "manifest.json"
        if not manifest_path.exists():
            return []
        with open(manifest_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return sorted(raw.keys())
