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

__version__ = "0.2.41"
__author__ = "Malcom3D"
__description__ = "Common core classes and library"

import os, sys
import numpy as np

decimals = 18
np.set_printoptions(precision=decimals, floatmode='fixed', threshold=np.inf)

from .core.entity_manager import EntityManager
from .utils.config import Config, SystemConfig, AcousticDomainConfig, SourceConfig, OutputConfig, ObjectConfig

from .sts.shared_text_storage import SharedTextStorage, TextPayload, get_shared_text_storage
from .sts.shared_text_storage_reader import SharedTextStorageReader

from .lib.acoustic_shader import AcousticCoefficients, AcousticProperties, AcousticShader

from .lib.klepto_entity_store import KleptoEntityStore
from .lib.blosc2_pickle import PicklableBlosc2NDArray
from .lib.resume_data import ResumeData
from .lib.frequency_bands import FrequencyBands
from .lib.filter import LinkwitzRileyFilter
from .lib.interpolator import FrequencyInterpolator, Frequency3DInterpolator
from .lib.frequency_response import SpatialFrequencyResponse
from .lib.shape_properties import ShapeType, ShapeProperties
from .lib.primitive_geometry import PrimitiveGeometry
from .lib.score_data import ScoreEvent, ScoreTrack
from .lib.approx2faust import Approx2Faust
from .lib.cubicspline_with_nan import CubicSplineWithNaN
from .lib.collision_data import CollisionType, CollisionData
from .lib.force_data import ContactType, ForceData, ForceDataSequence
from .lib.hertzian_contact import HertzianContact
from .lib.modal_vertices import ModalVertices
from .lib.trajectory_data import tmpTrajectoryData, TrajectoryData
from .lib.particles_trajectory_data import ParticlesTrajectoryData
from .lib.particles_interpolator import ParticlesInterpolator
from .lib.fracture_data import FractureEvent, FractureType, FragmentData

from .lib.functions import _mesh_to_obj, _acoustic_domain_mesh, _load_mesh, _load_pose, _generate_lib, _generate_band_frequencies, _euler_to_rotation_matrix, _parse_lib, _update_status, _cartesian_to_spherical, _trilinear_interpolate, _degrees_to_radians, _compute_rayleigh_damping, _mono_to_bands, _compute_face_normals, _adjust_for_fracture_shard, _generate_stochastic_lib, _generate_physical_lib, _load_particle, _count_deep, _world_to_local, _points_in_mesh, _closest_point_on_triangle, _point_triangle_distance, _segment_segment_distance, _triangle_triangle_distance, _any_triangle_contact, _points_are_coplanar, _remove_coplanar_points

from .lib.debug_utils import debug_print, set_debug, set_debug_prefix, set_debug_output

__all__ = [
    'EntityManager',
    'KleptoEntityStore',
    'PicklableBlosc2NDArray',
    'ResumeData',
    'Config',
    'SystemConfig',
    'AcousticDomainConfig',
    'SourceConfig',
    'OutputConfig',
    'ObjectConfig',
    'AcousticCoefficients',
    'AcousticProperties',
    'AcousticShader',
    'FrequencyBands',
    'LinkwitzRileyFilter',
    'FrequencyInterpolator',
    'Frequency3DInterpolator',
    'SpatialFrequencyResponse',
    'ShapeType',
    'ShapeProperties',
    'PrimitiveGeometry',
    'CollisionType',
    'CollisionData',
    'ContactType',
    'ForceData',
    'ForceDataSequence',
    'HertzianContact',
    'ModalVertices',
    'ScoreEvent',
    'ScoreTrack',
    'Approx2Faust',
    'tmpTrajectoryData',
    'TrajectoryData',
    'ParticlesTrajectoryData',
    'ParticlesInterpolator',
    'FractureEvent',
    'FractureType',
    'FragmentData',
    'CubicSplineWithNaN',
    'debug_print',
    'set_debug',
    'set_debug_prefix',
    'set_debug_output',
    '_mesh_to_obj',
    '_acoustic_domain_mesh',
    '_load_mesh',
    '_load_pose',
    '_load_particle',
    '_generate_band_frequencies',
    '_euler_to_rotation_matrix',
    '_parse_lib',
    '_generate_lib',
    '_generate_physical_lib',
    '_generate_stochastic_lib',
    '_update_status',
    '_cartesian_to_spherical',
    '_trilinear_interpolate',
    '_degrees_to_radians',
    '_compute_rayleigh_damping',
    '_mono_to_bands',
    '_compute_face_normals',
    '_adjust_for_fracture_shard',
    '_count_deep',
    '_world_to_local',
    '_points_in_mesh',
    '_closest_point_on_triangle',
    '_point_triangle_distance',
    '_segment_segment_distance',
    '_triangle_triangle_distance',
    '_any_triangle_contact',
    '_points_are_coplanar',
    '_remove_coplanar_points',
    'SharedTextStorage',
    'SharedTextStorageReader',
    'get_shared_text_storage',
    'TextPayload',
]
