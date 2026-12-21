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

from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

# Tunables
_DEFAULT_CHUNK_SIZE = 1 << 20          # 1 MiB content-addressed chunks
_DEFAULT_LRU_BYTES = 256 << 20          # 256 MiB decoded-dict LRU
_DEFAULT_MAX_PAYLOAD_BYTES = 1 << 30    # 1 GiB hard cap per subgroup write
_INTERN_MAX_LEN = 80                    # only intern short strings (same as your snippet)

_KEY = Union[str, int]
_VALUE = Union[str, int, float, bool, None]
_PAYLOAD = Dict[_KEY, List[_VALUE]]

