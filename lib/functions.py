import os
import re
import sys
import logging
import random
import string
import trimesh
import numpy as np
import numba as nb
import resampy
import soundfile as sf
from scipy.spatial import cKDTree
from typing import Any, Tuple, Optional, List, Union, Dict

from ..lib.filter import LinkwitzRileyFilter
from ..lib.debug_utils import debug_print, set_debug, set_debug_prefix

def _mesh_to_obj(vertices: np.ndarray, normals: np.ndarray, faces: np.ndarray, obj_file: str, resonance: bool = False):
    """
    Convert an npz mesh file to Wavefront OBJ format.
    
    Args:
        vertices: numpy array with indexed vertices
        normals: numpy array with vertex normals
        faces: numpy array with faces indices
        obj_file: Path where the output .obj file will be saved
    """
    # Create trimesh object
    vertices, normals, faces = _clear_mesh_rotation(vertices=vertices, vertex_normals=normals, faces=faces)
    mesh = trimesh.Trimesh(vertices=vertices, vertex_normals=normals, faces=faces)

    # Create simplified convex hull for resonance model
    if resonance:
        try:
            simplified = mesh.simplify_quadric_decimation(percent=0.5, aggression=0)
            if not simplified.is_volume or not simplified.is_watertight or not simplified.is_winding_consistent and simplified.is_empty:
                simplified.fix_normals()
                _ = simplified.fill_holes()
                simplified = simplified.process(validate=True)
                if simplified.is_volume and simplified.is_watertight and simplified.is_winding_consistent and not simplified.is_empty:
                    simplified.export(f"{obj_file.removesuffix('.obj')}_resonance.obj", include_normals=True, file_type='obj')
        except: 
            pass

    # Export as obj
    mesh.export(obj_file, file_type='obj')
    return

def _clear_mesh_rotation(vertices: np.ndarray, vertex_normals: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Align local mesh axis to global axis using rigid transformation matrix.
    
    This function computes the rotation matrix that aligns the mesh's principal
    axes with the global coordinate axes (X, Y, Z) and applies it to both
    vertices and normals.
    
    Parameters:
    -----------
    vertices : np.ndarray
        Vertex positions (N, 3) in local coordinates
    vertex_normals : np.ndarray
        Vertex normals (N, 3) in local coordinates
    faces : np.ndarray
        Face indices (M, 3)
        
    Returns:
    --------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        Transformed vertices, vertex_normals, and faces (faces unchanged)
    """
    # Compute the centroid of the mesh
    centroid = np.mean(vertices, axis=0)
    
    # Center the vertices around the origin for PCA
    centered_vertices = vertices - centroid
    
    # Compute the covariance matrix
    covariance_matrix = np.cov(centered_vertices.T)
    
    # Perform eigendecomposition to find principal axes
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    
    # Sort eigenvectors by eigenvalue (descending order)
    # This gives us the principal axes in order of importance
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]
    
    # Ensure right-handed coordinate system
    # The third axis should be the cross product of the first two
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 2] = -eigenvectors[:, 2]
    
    # The rotation matrix that aligns principal axes with global axes
    # This is the transpose of the eigenvectors matrix
    rotation_matrix = eigenvectors.T
    
    # Apply rotation to vertices
    rotated_vertices = (rotation_matrix @ centered_vertices.T).T
    
    # Apply rotation to vertex_normals
    # For vertex_normals, we use the inverse transpose of the rotation matrix
    # Since rotation matrices are orthogonal, inverse transpose = rotation matrix
    rotated_normals = (rotation_matrix @ vertex_normals.T).T
    
    # Normalize the rotated normals
    norm_magnitudes = np.linalg.norm(rotated_normals, axis=1, keepdims=True)
    norm_magnitudes[norm_magnitudes == 0] = 1  # Avoid division by zero
    rotated_normals = rotated_normals / norm_magnitudes
    
    # The faces remain unchanged since they are just indices
    rotated_faces = faces
    
    return rotated_vertices, rotated_normals, rotated_faces


def _acoustic_domain_mesh(config: Any) -> trimesh.Trimesh:
    """ Return the AcousticDomain as mesh """
    ac_geometry = np.array(config.acoustic_domain.geometry)
    ac_max = np.array([max(ac_geometry[i][0] for i in range(len(ac_geometry))), max(ac_geometry[i][1] for i in range(len(ac_geometry))), max(ac_geometry[i][2] for i in range(len(ac_geometry)))])
    ac_min = np.array([min(ac_geometry[i][0] for i in range(len(ac_geometry))), min(ac_geometry[i][1] for i in range(len(ac_geometry))), min(ac_geometry[i][2] for i in range(len(ac_geometry)))])
    ac = trimesh.creation.box(bounds=(ac_min,ac_max))
    return ac

def _load_mesh(obj_config: Any, frame_idx: int, use_proxy_path: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load mesh for an object at a given frame index."""
    if obj_config.static:
        # For static, load once
        filename = obj_config.obj_path
        if use_proxy_path and obj_config.proxy_type is not False:
            filename = f"{obj_config.obj_path}/proxy"
        # Assume single npz file or directory with one file
        if os.path.isdir(obj_config.obj_path):
            files = [f for f in os.listdir(obj_config.obj_path) if f.endswith('.npz')]
            filename = os.path.join(obj_config.obj_path, files[0])
        else:
            filename = obj_config.obj_path
    else:
        # For dynamic, load sequence
        obj_path = obj_config.obj_path
        if use_proxy_path and obj_config.proxy_type is not False:
            obj_path = f"{obj_config.obj_path}/proxy"
        items = os.listdir(obj_path)
        items = [x for x in items if x.endswith('.npz')]
        filenames = sorted(items, key=lambda x: int(''.join(filter(str.isdigit, x))))
        filename = os.path.join(obj_path, filenames[frame_idx])

#    data = np.load(filename, allow_pickle=False)
    # Use loading with context manager
    try:
        with np.load(filename) as data:
            vertices = data[data.files[0]]
            normals = data[data.files[1]]
            faces = data[data.files[2]]
    except:
        debug_print(f"_load_mesh Exception with file: {filename}, frame: {frame_idx}.")
        debug_print(f"_load_mesh retriryng...")
        try:
            with np.load(filename, allow_pickle=False) as data:
                vertices = data[data.files[0]]
                normals = data[data.files[1]]
                faces = data[data.files[2]]
        except Exception as e:
            debug_print("_load_mesh Exception:", e)

    return vertices, normals, faces

def _load_pose(config_obj: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Load all pose sequence for an object."""
    for obj_type in ['SourceConfig', 'OutputConfig', 'ObjectConfig']:
        if obj_type in str(type(config_obj)):
            type_error = False
            pose_path = config_obj.pose_path
            obj_name = config_obj.name

            npz_file = os.path.join(pose_path, f"{obj_name}.npz")

            if not npz_file:
                raise ValueError(f"No pose files found for {obj_name} in {pose_path}")

            pose = np.load(npz_file)
            positions = pose[pose.files[0]]
            rotations = pose[pose.files[1]]
            break
        else:
            type_error = True

    if type_error:
        raise ValueError(f"{config_obj} is not of know type: SourceConfig, OutputConfig, ObjectConfig.")
    else:
        return positions, rotations

def _load_particle(particle_cfg: Any) -> Dict[int, Dict[str, Dict]]:
    """Load all particles poses sequence for a particles object."""
    data_path = particle_cfg.obj_path

    npz_files = [f for f in os.listdir(data_path) if f.endswith('.npz')]

    positions, rotations, sizes, states = ([] for _ in range(4))
    for filename in sorted(npz_files):
        data = np.load(os.path.join(data_path, filename))
        positions.append(data[data.files[0]])
        rotations.append(data[data.files[1]])
        sizes.append(data[data.files[2]])
        states.append(data[data.files[3]])

    positions = np.array(positions)
    rotations = np.array(rotations)
    sizes = np.array(sizes)
    states = np.array(states)

    return positions, rotations, sizes, states

def _generate_band_frequencies(lowest_frequency: float, higher_frequency: float, bands_per_octave: float):
    """
    Generate frequencies from lowest_frequency to higher_frequency with specified steps per octave
    """
    frequencies = []
    current_freq = lowest_frequency
    
    if bands_per_octave > 0:
        # Calculate the frequency ratio for one step
        step_ratio = 2 ** (1 / bands_per_octave)

        while current_freq <= higher_frequency:
            frequencies.append(current_freq)
            current_freq *= step_ratio
    else:
        frequencies.append(current_freq)

    return frequencies

def _euler_to_rotation_matrix(q: np.ndarray, degrees=False):
    """
    Convert Euler angles to rotation matrix (ZYX convention).
   
    Parameters:
    -----------
    q : np.ndarray
        yaw, pitch, roll
        yaw : float
            Rotation around Z axis (yaw)
        pitch : float
            Rotation around Y axis (pitch)
        roll : float
            Rotation around X axis (roll)
    degrees : bool, optional
        If True, input angles are in degrees. Default is False (radians).

    Returns:
    --------
    R : np.ndarray
        3x3 rotation matrix
    """
    roll, pitch, yaw = q

    if degrees:
        # Convert degrees to radians
        yaw = np.radians(yaw)
        pitch = np.radians(pitch)
        roll = np.radians(roll)

    # Precompute trigonometric functions
    cy = np.cos(yaw)
    sy = np.sin(yaw)
    cp = np.cos(pitch)
    sp = np.sin(pitch)
    cr = np.cos(roll)
    sr = np.sin(roll)

    # ZYX rotation matrix (R = Rz(yaw) * Ry(pitch) * Rx(roll))
    R = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr]
    ])

    return R


def _parse_lib(lib_content: str):
    """
    Parse mesh2faust .lib file content

    Args:
        lib_content: String content of the .lib file

    Returns:
        Dictionary with modal parameters
    """
    freq_pattern = r'modeFreqsUnscaled.*?=.*?ba\.take.*?$$(.*?)$$'
    t60_pattern = r'modesT60s.*?=.*?t60Scale.*?ba\.take.*?$$(.*?)$$'
    gain_pattern = r'modesGains.*?=.*?waveform\{(.*?)\}'
    parentesis_match = r'\(([^()]+)\)'
    tuple_match = r'\d+\.?\d+'

    with open(lib_content, 'r') as file:
        lines = file.readlines()
        frequencies, t60s, gains = ([] for _ in range(3))
        for line in lines:
            line = line.replace('-nan','1')
            # Extract frequencies from modeFreqsUnscaled
            freq_match = re.search(freq_pattern, line, re.DOTALL)
            if not freq_match == None:
                freq_tuple_match = re.findall(tuple_match, freq_match.group())
                if not len(freq_tuple_match) == 0:
                    frequencies = [float(f) for f in freq_tuple_match]
                    break
        for line in lines:
            # Extract T60 values
            t60_match = re.search(t60_pattern, line, re.DOTALL)
            if not t60_match == None:
                t60_par_match = re.findall(parentesis_match, t60_match.group())
                if not t60_par_match == None and t60_par_match[0] == 'n':
                    try:
                        t60_tuple_match = re.findall(tuple_match, t60_par_match[1])
                        if not t60_tuple_match == None:
                            t60s = [float(f) for f in t60_tuple_match]
                            break
                    except:
                        break
                else:
                    t60_tuple_match = re.findall(tuple_match, t60_par_match[0])
                    if not t60_tuple_match == None:
                        t60s = [float(f) for f in t60_tuple_match]
        for line in lines:
            # Extract nExPos
            nExPos_match = r'nExPos.*?=\s*(\d+)'
            nExPos = re.match(nExPos_match, line, re.DOTALL)
            if not nExPos == None:
                nExPos_pattern = r'\s*(\d+)'
                nExPos = re.search(nExPos_pattern, nExPos.group())
                if not nExPos == None:
                    nExPos = int(nExPos.group())
                    break
        for line in lines:
            # Extract gains - this is complex due to the large waveform
            gain_match = re.search(gain_pattern, line, re.DOTALL)
            if not gain_match == None:
                gain_tuple_match = re.findall(gain_pattern, gain_match.group())
                gain_tuple_match = re.sub("'", "", gain_tuple_match[0])
                if not gain_tuple_match == None:
                    try:
                        gains = [float(f) for f in gain_tuple_match.split(",")]
                    except:
                        break

    # validate data
    if len(frequencies) == 0 or len(t60s) == 0 or len(gains) == 0:
        return {
            'frequencies': np.array([]),
            't60s': np.array([]),
            'gains': np.array([]),
            'nModes': 0
        }
    elif not len(frequencies) == len(t60s):
        if len(frequencies) > len(t60s):
            frequencies = np.array(frequencies)[:len(t60s)]
            t60s = np.array(t60s)
        elif len(t60s) > len(frequencies):
            t60s = np.array(t60s)[:len(frequencies)]
            frequencies = np.array(frequencies)
    else:
        frequencies = np.array(frequencies)
        t60s = np.array(t60s)

    fg_ratio = float(len(gains)/frequencies.shape[0])
    if not fg_ratio.is_integer() and not np.floor(fg_ratio) == 0:
        n_gains = frequencies.shape[0] * int(np.floor(fg_ratio))
        gains = np.hsplit(np.array(gains)[:n_gains], int(np.floor(fg_ratio)))
    elif fg_ratio.is_integer():
        gains = np.hsplit(np.array(gains), len(gains)/frequencies.shape[0])
    else:
        return {
            'frequencies': np.array([]),
            't60s': np.array([]),
            'gains': np.array([]),
            'nModes': frequencies.shape[0]
        }
    nModes = frequencies.shape[0]

    return {
        'frequencies': frequencies,
        't60s': t60s,
        'gains': gains,
        'nModes': nModes
    }


def _generate_physical_lib(obj_name: str, vertices: np.ndarray, faces: np.ndarray, obj_file: str, young_modulus: float, poisson_ratio: float, density: float, damping: float, minmode: float, maxmode: float, expos: List[int], output_name: str, n_modes: int) -> str:
    """
    Generate a physically-plausible modal model using rules of thumb and analytical approximations for simple geometries.

    Parameters: 
    -----------
    obj_name: str
        Name of mesh
    output_name : str
        Name for the Faust output
    min_freq : float
        Minimum frequency
    max_freq : float
        Maximum frequency

    Returns:
    --------
    str
        Analytic approximated Faust .lib file content
    """

    # Calculate basic geometry properties
    # Bounding box dimensions
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    bbox_size = bbox_max - bbox_min

    # Volume approximation using convex hull
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(vertices)
        volume = hull.volume
        surface_area = hull.area
    except:
        # Fallback to bounding box volume
        volume = np.prod(bbox_size)
        surface_area = 2 * (bbox_size[0]*bbox_size[1] + bbox_size[1]*bbox_size[2] + bbox_size[0]*bbox_size[2])

    # Mass
    mass = density * volume

    # Characteristic length (for scaling)
    char_length = np.cbrt(volume)

    # Calculate material properties
    shear_modulus = young_modulus / (2 * (1 + poisson_ratio))
    bulk_modulus = young_modulus / (3 * (1 - 2*poisson_ratio))

    # Wave speeds
    c_longitudinal = np.sqrt(young_modulus * (1 - poisson_ratio) / ((1 + poisson_ratio) * (1 - 2*poisson_ratio) * density))
    c_shear = np.sqrt(shear_modulus / density)
    c_surface = np.sqrt(young_modulus / (density * (1 - poisson_ratio**2)))

    # Aspect ratios for geometry-dependent frequency scaling
    aspect_ratios = bbox_size / char_length
    aspect_ratio_factor = np.sqrt(np.mean(aspect_ratios**2))

    # Generate modal frequencies using physical rules of thumb
    frequencies = []

    # Fundamental frequency approximations for different modes
    # Based on vibration of plates, beams, and solid bodies

    # Flexural modes (bending) - based on plate theory
    # f = (alpha * h / (2*pi*L^2)) * sqrt(E/(12*rho*(1-nu^2)))
    h = np.min(bbox_size)  # Thickness
    L = np.max(bbox_size)  # Length
    flexural_factor = h / (L**2) * np.sqrt(young_modulus / (12 * density * (1 - poisson_ratio**2)))

    # Longitudinal modes
    # f = n * c_longitudinal / (2*L)
    longitudinal_factor = c_longitudinal / (2 * L)

    # Torsional modes
    # f = n * c_shear / (2*L) * geometric_factor
    torsional_factor = c_shear / (2 * L) * aspect_ratio_factor

    # Generate frequencies with physical spacing
    for i in range(n_modes):
        # Mode type based on index (alternate between flexural, longitudinal, torsional)
        mode_type = i % 3
        mode_order = i // 3 + 1

        if mode_type == 0:  # Flexural
            # Modal frequency increases with square of mode number
            alpha = [1.875, 4.694, 7.855, 10.996, 14.137][min(mode_order-1, 4)]
            f = alpha**2 * flexural_factor / (2 * np.pi)
        elif mode_type == 1:  # Longitudinal
            f = mode_order * longitudinal_factor
        else:  # Torsional
            f = mode_order * torsional_factor

        # Add small geometric perturbation based on irregularity
        # This accounts for non-ideal geometry
        irregularity = np.random.uniform(0.95,  1.05)
        f *= irregularity

        # Ensure frequency is within bounds
        f = np.clip(f, minmode, maxmode)
        frequencies.append(f)

    # Sort frequencies
    frequencies = np.sort(frequencies)

    # Generate mode shapes (normalized)
    num_vertices = len(vertices)
    mode_shapes = np.zeros((n_modes, num_vertices, 3))

    # Use spherical harmonics-like patterns based on vertex positions
    for i, f in enumerate(frequencies):
        # Normalize vertex positions to [-1, 1]
        normalized_pos = 2 * (vertices - bbox_min) / bbox_size - 1

        # Generate mode shape using combinations of spatial harmonics
        # This approximates the actual eigenmodes
        kx = (i // 3 + 1) * np.pi / 2
        ky = ((i + 1) // 3 + 1) * np.pi / 2
        kz = ((i + 2) // 3 + 1) * np.pi / 2

        # Different mode shapes for different mode types
        if i % 3 == 0:
            # Flexural-like mode (bending)
            mode_shapes[i, :, 0] = np.sin(kx * normalized_pos[:, 0]) * \
                                   np.cos(ky * normalized_pos[:, 1]) * \
                                   np.cos(kz * normalized_pos[:, 2])
            mode_shapes[i, :, 1] = np.cos(kx * normalized_pos[:, 0]) * \
                                   np.sin(ky * normalized_pos[:, 1]) * \
                                   np.cos(kz * normalized_pos[:, 2])
            mode_shapes[i, :, 2] = np.cos(kx * normalized_pos[:, 0]) * \
                                   np.cos(ky * normalized_pos[:, 1]) * \
                                   np.sin(kz * normalized_pos[:, 2])
        elif i % 3 == 1:
            # Longitudinal-like mode (compression)
            mode_shapes[i, :, 0] = np.cos(kx * normalized_pos[:, 0]) * \
                                   np.cos(ky * normalized_pos[:, 1]) * \
                                   np.cos(kz * normalized_pos[:, 2])
            mode_shapes[i, :, 1] = np.cos(kx * normalized_pos[:, 0]) * \
                                   np.cos(ky * normalized_pos[:, 1]) * \
                                   np.cos(kz * normalized_pos[:, 2])
            mode_shapes[i, :, 2] = np.cos(kx * normalized_pos[:, 0]) * \
                                   np.cos(ky * normalized_pos[:, 1]) * \
                                   np.cos(kz * normalized_pos[:, 2])
        else:
            # Torsional-like mode (twisting)
            mode_shapes[i, :, 0] = -normalized_pos[:, 2] * \
                                   np.sin(kx * normalized_pos[:, 0]) * \
                                   np.cos(ky * normalized_pos[:, 1])
            mode_shapes[i, :, 1] = normalized_pos[:, 2] * \
                                   np.cos(kx * normalized_pos[:, 0]) * \
                                   np.sin(ky * normalized_pos[:, 1])
            mode_shapes[i, :, 2] = np.cos(kx * normalized_pos[:, 0]) * \
                                   np.cos(ky * normalized_pos[:, 1])

        # Normalize mode shape
        norm = np.linalg.norm(mode_shapes[i])
        if norm > 0:
            mode_shapes[i] /= norm

    # Calculate modal mass (simplified - assuming uniform distribution)
    modal_mass = np.ones(n_modes) * mass / n_modes

    # Calculate damping ratios (based on typical material damping)
    # Use Rayleigh damping model: alpha and beta coefficients
    omega = 2 * np.pi * frequencies
    alpha_rayleigh, beta_rayleigh = _compute_rayleigh_damping(minmode, maxmode, damping)

    damping_ratios = (alpha_rayleigh / (2 * omega) + beta_rayleigh * omega / 2)

    # Clamp damping to reasonable range
    damping_ratios = np.clip(damping_ratios, 0.001, 0.05)

    # Calculate T60 values from damping ratios
    # T60 = 6.9078 / (2 * pi * f * damping_ratio)
    # This is the time for the mode to decay by 60dB
    t60s = 6.9078 / (2 * np.pi * frequencies * damping_ratios)
    t60s = np.clip(t60s, 0.01, 10.0)  # Clamp to reasonable range

    # Format frequencies string
    freq_str = str(tuple([float(frequencies[idx]) for idx in range(n_modes)])).replace(' ','').replace('(','').replace(')','')

    # Calculate gains for each mode and excitation point
    gains = np.zeros((n_modes, len(expos)))
    
    # For each excitation point, calculate the gain based on mode shape amplitude
    for exp_idx, exp_vertex in enumerate(expos):
        for mode_idx in range(n_modes):
            # Gain is proportional to the mode shape amplitude at the excitation point
            # and inversely proportional to the modal mass
            if exp_vertex < num_vertices:
                mode_amplitude = np.linalg.norm(mode_shapes[mode_idx, exp_vertex])
                gains[mode_idx, exp_idx] = mode_amplitude / np.sqrt(modal_mass[mode_idx])
            else:
                gains[mode_idx, exp_idx] = 0.0

    # Normalize gains to reasonable range
    if np.max(np.abs(gains)) > 0:
        gains = gains / np.max(np.abs(gains)) * 0.5  # Scale to max 0.5

    # Format gains as waveform string
    # Flatten gains matrix to 1D array
    gains_flat = gains.flatten()
    gain_waveform = str(tuple([float(gains_flat[idx]) for idx in range(gains_flat.shape[0])])).replace(' ','').replace('(','').replace(')','')

    # Format T60 string
    t60_str = str(tuple([float(t60s[idx]) for idx in range(n_modes)])).replace(' ','').replace('(','').replace(')','')

    header = f"Analytic approximated modal model fallback for {obj_name}"

    generator = "_generate_physical_lib"

    return _generate_lib(header=header, generator=generator, output_name=output_name, n_modes=n_modes, n_vertices=len(expos), t60_str=t60_str, gain_waveform=gain_waveform, freq_str=freq_str, min_freq=minmode, max_freq=maxmode, young_modulus=young_modulus, poisson_ratio=poisson_ratio, density=density, damping=damping)


def _generate_stochastic_lib(obj_name: str, output_name: str, min_freq: float, max_freq: float, n_expos: int = None, n_modes: int = None, young_modulus: float = None, poisson_ratio: float = None, density: float = None, damping: float = None) -> str:
    """
    Generate stochastic Faust lib when other method do not found modes
    
    Parameters: 
    -----------
    obj_name: str
        Name of mesh
    output_name : str
        Name for the Faust output
    min_freq : float
        Minimum frequency
    max_freq : float
        Maximum frequency
    n_expos : int
        Number of voxels or vertices

    Returns:
    --------
    str
        Stochastic Faust .lib file content
    """
    n_expos = 1 if n_expos is None else n_expos
    n_modes = 1 if n_modes is None else n_modes
    rayleigh_scale = damping * density * poisson_ratio

    freq = np.sort(np.random.uniform(min_freq, max_freq, size=(n_modes,)))
    for _ in range(n_modes):
        freq = np.sort(np.random.chisquare(df=freq, size=(n_modes)))
    freq_str = str(tuple([float(freq[idx]) for idx in range(n_modes)])).replace(' ','').replace('(','').replace(')','')

    norm_rayl = np.array([])
    for _ in range(n_expos):
        rayl = np.random.rayleigh(scale=rayleigh_scale, size=(n_modes,))
        norm_rayl = np.append(norm_rayl, rayl/np.max(rayl))
    gain_waveform = str(tuple([float(norm_rayl[idx]) for idx in range(norm_rayl.shape[0])])).replace(' ','').replace('(','').replace(')','')

    t60_str = str(tuple([float(np.linalg.norm(np.random.dirichlet(alpha=(density, min_freq, max_freq), size=20), axis=1)[idx]) for idx in range(n_modes)])).replace(' ','').replace('(','').replace(')','')

    header = f"Stochastic modal model fallback for {obj_name}"

    generator = "_generate_stochastic_lib"
  
    return _generate_lib(header=header, generator=generator, output_name=output_name, n_modes=n_modes, n_vertices=n_expos, t60_str=t60_str, gain_waveform=gain_waveform, freq_str=freq_str, min_freq=min_freq, max_freq=max_freq, young_modulus=young_modulus, poisson_ratio=poisson_ratio, density=density, damping=damping)

def _generate_lib(header: str, generator: str, output_name: str, n_modes: int, n_vertices: int, t60_str: str, gain_waveform: str, freq_str: str, min_freq: float = None, max_freq: float = None, proxy_type: int = None, proxy_name: str = None, young_modulus: float = None, poisson_ratio: float = None, density: float = None, damping: float = None) -> str:

    material = ""
    if young_modulus is not None:
        material += f"E={young_modulus}, "
    if poisson_ratio is not None:
        material += f"ν={poisson_ratio}, "
    if density is not None:
        material += f"ρ={density}, "
    if damping is not None:
        material += f"ζ={damping}, "
        if min_freq is not None and max_freq is not None:
            alpha, beta = _compute_rayleigh_damping(min_freq, max_freq, damping)
            material += f"α={alpha}, β={beta}"

    proxy_str = ""
    if proxy_type is not None:
        proxy_str += f"type {proxy_type} "
    if proxy_name is not None:
        proxy_str += f"({proxy_name})"

    # Build the complete Faust lib content
    faust_lib = f"""
// ------------------------------------------------------------
// {header}
// Generated by {generator}
// Modes: {n_modes}, Vertices: {n_vertices}
// Frequency range: {min_freq:.1f} - {max_freq:.1f} Hz
// Material: {material}
// Proxy: {proxy_str}
// ------------------------------------------------------------

declare name        "{output_name}";
declare version     "0.1";
declare author      {generator};
declare license     "GPL";

import("stdfaust.lib");

// Modal parameters
nModes = {n_modes};
nExPos = {n_vertices};

// Mode frequencies (Hz)
modeFreqsUnscaled = ba.take(n+1, ({freq_str}));
modeFreqs(mode) = modeFreqsUnscaled(mode);

// Mode gains (nModes x nExPos)
modesGains = waveform{{{gain_waveform}}};

// T60 decay times (seconds)
modesT60s = t60Scale : ba.take(nModes, ({t60_str}));

// Process function
process = no.process;
"""

    return faust_lib

def _update_status(status_dir: str, filename: str, progress: Optional[int] = None, skip: int = 1) -> float:
    """Return the qualified name of the caller `skip` frames up the stack."""
    logger = logging.getLogger(__name__)
    try:
        frame = sys._getframe(skip)
    except (ValueError, AttributeError):
        step_name = None

    try:
        name = frame.f_code.co_name
        if (self_obj := frame.f_locals.get("self")) is not None:
            step_name = f"{type(self_obj).__name__}.{name}"
        if (cls_obj := frame.f_locals.get("cls")) is not None:
            step_name = f"{cls_obj.__name__}.{name}" 
        step_name = name
    finally:
        del frame

    if step_name is not None:
        mode = 'a' if os.path.exists(f"{status_dir}/step_done") else 'w'
        with open(f"{status_dir}/step_done", mode) as file:
            file.write(f"{step_name}\n")
    
    """Update progress on file and completion of step using the qualified name of the caller `skip` frames up the stack."""
    if progress is not None:
        with open(f"{status_dir}/{filename}", 'w') as file:
            file.write(f"{progress}")
        return progress

def _cartesian_to_spherical(x: float, y: float, z: float) -> Tuple[float, float, float]:
    """
    Convert cartesian coordinates to spherical coordinates.

    Args:
        x, y, z: Cartesian coordinates

    Returns:
        (azimuth, elevation, radius) in degrees and units
    """
    radius = np.sqrt(x*x + y*y + z*z)

    if radius == 0:
        return 0.0, 0.0, 0.0

    azimuth = np.arctan2(y, x)
    elevation = np.arcsin(z / radius)

    return azimuth, elevation, radius

@nb.njit(parallel=True, fastmath=True, cache=True)
def _trilinear_interpolate(field: np.ndarray, position: Tuple[float, float, float]) -> float:
    """Fast trilinear interpolation using numba"""
    i, j, k = position
   
    i0, j0, k0 = int(np.floor(i)), int(np.floor(j)), int(np.floor(k))
    i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
   
    # Check bounds
    if (i0 < 0 or i1 >= field.shape[0] or
        j0 < 0 or j1 >= field.shape[1] or
        k0 < 0 or k1 >= field.shape[2]):
        return 0.0
   
    # Calculate interpolation weights
    di, dj, dk = i - i0, j - j0, k - k0
    di1, dj1, dk1 = 1.0 - di, 1.0 - dj, 1.0 - dk

    # Get the 8 corner values
    v000 = field[i0, j0, k0]
    v001 = field[i0, j0, k1]
    v010 = field[i0, j1, k0]
    v011 = field[i0, j1, k1]
    v100 = field[i1, j0, k0]
    v101 = field[i1, j0, k1]
    v110 = field[i1, j1, k0]
    v111 = field[i1, j1, k1]

    # Trilinear interpolation
    c00 = v000 * di1 + v100 * di
    c01 = v001 * di1 + v101 * di
    c10 = v010 * di1 + v110 * di
    c11 = v011 * di1 + v111 * di

    c0 = c00 * dj1 + c10 * dj
    c1 = c01 * dj1 + c11 * dj

    value = c0 * dk1 + c1 * dk

    return value

def _norm(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > eps else np.array([0.0, 0.0, 1.0])


def _azimuth_elevation(direction: np.ndarray) -> tuple:
    """Direction (listener->source or source->listener) to az/el in radians.
    Convention: +Z up, azimuth around Z from +X toward +Y."""
    d = _norm(direction)
    az = np.arctan2(d[1], d[0])
    el = np.arcsin(np.clip(d[2], -1.0, 1.0))
    return az, el


def _dir_from_az_el(az: float, el: float) -> np.ndarray:
    ce = np.cos(el)
    return np.array([ce * np.cos(az), ce * np.sin(az), np.sin(el)])


def _path_lengths(origins: np.ndarray, hit_points: np.ndarray) -> np.ndarray:
    """Length of each segment origins[i] -> hit_points[i]."""
    return np.linalg.norm(hit_points - origins, axis=1)

def _degrees_to_radians(phase_coeffs, input_unit='auto'):
    """
    Verify if phase coefficients are in normalized radians and convert if needed.

    Parameters:
    -----------
    phase_coeffs : np.array
        Array of phase coefficients
    input_unit : str, optional
        Input unit type: 'radians', 'degrees', 'gradians', or 'auto' (default)
        If 'auto', the function will attempt to detect the unit

    Returns:
    --------
    normalized_phase : np.array
        normalized_phase : phase coefficients in normalized radians [-π, π]
    """
    # Make a copy to avoid modifying the original array
    phase = phase_coeffs.copy()
    was_normalized = False

    if input_unit == 'auto':
        # Auto-detection logic
        max_abs = np.max(np.abs(phase))

        if max_abs <= np.pi:
            # Likely already in radians
            original_unit = 'radians'
        elif max_abs <= 180:
            # Likely in degrees
            original_unit = 'degrees'
            was_normalized = True
        elif max_abs > 180:
            # Likely in gradians
            original_unit = 'gradians'
            was_normalized = True
        else:
            # Default to radians if uncertain
            original_unit = 'radians'
            debug_print("Error: Could not auto-detect unit with certainty.")
            return None
    else:
        original_unit = input_unit
        was_normalized = (input_unit != 'radians')

    # Perform conversion if needed
    if original_unit == 'degrees':
        # Convert degrees to radians
        phase = np.deg2rad(phase)
        was_normalized = True
    elif original_unit == 'gradians':
        # Convert gradians to radians (200 gradians = 180 degrees = π radians)
        phase = phase * (np.pi / 200)
        was_normalized = True

    # Normalize to [-π, π] range
    if was_normalized or input_unit == 'radians':
        phase = np.mod(phase + np.pi, 2 * np.pi) - np.pi

    return phase

def _compute_rayleigh_damping(f1: float, f2: float, xi1: float, xi2: float = None) -> Tuple[float, float]:
    """
    Compute Rayleigh damping coefficients α and β.

    Parameters:
    -----------
    f1 : float
        First frequency (Hz)
    f2 : float
        Second frequency (Hz)
    xi1 : float
        Damping ratio at f1 (dimensionless, e.g., 0.05 for 5%)
    xi2 : float
        Damping ratio at f2 (dimensionless, e.g., 0.05 for 5%)

    Returns:
    --------
    tuple : (alpha, beta)
        Mass-proportional coefficient α (1/s)
        Stiffness-proportional coefficient β (s)

    Notes:
    ------
    Rayleigh damping: C = αM + βK
    Damping ratio at frequency ω: ξ = α/(2ω) + βω/2
    """
    xi2 = xi1 if xi2 == None else xi2

    # Convert frequencies to angular frequencies (rad/s)
    omega1 = 2 * np.pi * f1
    omega2 = 2 * np.pi * f2

    # Solve the system of equations:
    # ξ1 = α/(2ω1) + βω1/2
    # ξ2 = α/(2ω2) + βω2/2

    # Create the coefficient matrix
    A = np.array([
        [1/(2*omega1), omega1/2],
        [1/(2*omega2), omega2/2]
    ])

    # Create the right-hand side vector
    b = np.array([xi1, xi2])

    # Solve for α and β
    try:
        alpha, beta = np.linalg.solve(A, b)
        return alpha, beta
    except np.linalg.LinAlgError:
        raise ValueError("The two frequencies must be different to compute unique Rayleigh damping coefficients.")

def _mono_to_bands(audio_file: str, sample_rate: int, frequency_bands: List[Tuple[float, float]]) -> List:
    """
    Convert audio_file to frequency dependent np.ndarray in npz file audio_npz.
    """
    # Read the audio file
    try:
        audio_data, sr = sf.read(audio_file)
    except Exception as e:
        raise FileNotFoundError(f"Could not read audio file {audio_file}: {e}")

    # Ensure mono audio
    if audio_data.ndim > 1:
        if audio_data.shape[1] > 1:
            # Convert to mono by averaging channels
            audio_data = np.mean(audio_data, axis=1)
            debug_print(f"Warning: Multi-channel audio converted to mono")

    # align sample_rate
    if not sample_rate == sr:
        audio_data = resampy.resample(audio_data, sr, sample_rate)

    # create an array of shape (n_bands,audio_length)
    n_bands = len(frequency_bands)
    audio_length = audio_data.shape[0]
    multi_bands_audio = np.zeros((n_bands,audio_length), dtype=np.float32)
    for index in range(n_bands):
        low_freq = frequency_bands[index][0]
        high_freq = frequency_bands[index][1]
        high_freq = high_freq if high_freq < sample_rate / 2 else (sample_rate / 2) - 1
        filtered_audio, sample_rate = LinkwitzRileyFilter.linkwitz_riley_bandpass_filter(audio_data, sample_rate, low_freq, high_freq)
        multi_bands_audio[index] = filtered_audio

    return multi_bands_audio

@nb.njit(parallel=True, fastmath=True, cache=True)
def _compute_face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute normals of all faces using numba."""
    n_faces = faces.shape[0]
    normals = np.zeros((n_faces, 3), dtype=np.float64)
    
    for i in nb.prange(n_faces):
        v0 = vertices[faces[i, 0]]
        v1 = vertices[faces[i, 1]]
        v2 = vertices[faces[i, 2]]
        
        # Cross product
        normal = np.cross(v1 - v0, v2 - v0)
        norm = np.sqrt(normal[0]**2 + normal[1]**2 + normal[2]**2)
        
        if norm > 1e-10:
            normals[i, 0] = normal[0] / norm
            normals[i, 1] = normal[1] / norm
            normals[i, 2] = normal[2] / norm
    
    return normals

def _adjust_for_fracture_shard(start_samples, stop_samples, sample_rate, sfps, config_obj1, config_obj2):
    """Adjust sample range for fracture and shard events."""
    if config_obj1.fractured == False and config_obj2.fractured == False and config_obj1.is_shard == False and config_obj2.is_shard == False:
        return start_samples, stop_samples

    fracture_samples1 = stop_samples
    if not config_obj1.fractured == False:
        fracture_samples = config_obj1.fractured * sample_rate / sfps
        if stop_samples >= fracture_samples >= start_samples:
            fracture_samples1 = fracture_samples
        elif start_samples > fracture_samples:
            fracture_samples1 = start_samples

    fracture_samples2 = stop_samples
    if not config_obj2.fractured == False:
        fracture_samples = config_obj2.fractured * sample_rate / sfps
        if stop_samples >= fracture_samples >= start_samples:
            fracture_samples2 = fracture_samples
        elif start_samples < fracture_samples:
            fracture_samples2 = start_samples

    shard_samples1 = start_samples
    if not config_obj1.is_shard == False:
        shard_samples = config_obj1.is_shard * sample_rate / sfps
        if stop_samples >= shard_samples >= start_samples:
            shard_samples1 = shard_samples
        elif stop_samples < shard_samples:
            shard_samples1 = stop_samples

    shard_samples2 = start_samples
    if not config_obj2.is_shard == False:
        shard_samples = config_obj2.is_shard * sample_rate / sfps
        if stop_samples >= shard_samples >= start_samples:
            shard_frame2 = shard_samples
        elif stop_samples < shard_samples:
            shard_samples2 = stop_samples

    fracture_samples = min(fracture_samples1, fracture_samples2)
    stop_samples = min(stop_samples, fracture_samples)

    shard_samples = max(shard_samples1, shard_samples2)
    start_samples = max(start_samples, shard_samples)

    return start_samples, stop_samples

def _count_deep(items: List[Any]) -> int:
    """Recursively count all non-list items in an arbitrarily nested list."""
    total = 0
    for item in items:
        if isinstance(item, list):
            total += _count_deep(item)
        else:
            total += 1
    return total

def _world_to_local(verts_world: np.ndarray, center: np.ndarray, euler_xyz: np.ndarray) -> np.ndarray:
    """
    Convert mesh vertices from world coordinates to local coordinates.

    Parameters
    ----------
    verts_world : (N, 3) array of vertices in world space
    center      : (1, 3) or (3,) array, mesh center in world space
    euler_xyz   : (1, 3) or (3,) array, XYZ Euler angles (in radians)

    Returns
    -------
    verts_local : (N, 3) array of vertices in local space
    """
    verts_world = np.asarray(verts_world, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64).reshape(3)
    euler_xyz = np.asarray(euler_xyz, dtype=np.float64).reshape(3)

    # Build rotation matrix from XYZ Euler angles.
    # NOTE: trimesh uses the convention R = Rx @ Ry @ Rz (intrinsic XYZ)
    R = trimesh.transformations.euler_matrix(*euler_xyz, axes='sxyz')[:3, :3]

    # Invert: local = R.T @ (world - center)
    verts_local = (verts_world - center) @ R  # equivalent to (R.T @ (v-c).T).T

    return verts_local

def _points_in_mesh(points, vertices, faces, chunk_size=1024, tol=0.5):
    """
    Test if points (N,3) are inside a triangle mesh defined by
    vertices (V,3) and faces (F,3), using the generalized winding number
    (solid angle sum). No ray casting.

    Parameters
    ----------
    points : (N,3) float array
    vertices : (V,3) float array
    faces : (F,3) int array (indices into vertices)
    chunk_size : int, process points in chunks to limit memory
    tol : float, threshold for inside/outside (0.5 = standard; values near 0/1)

    Returns
    -------
    inside : (N,) bool array
    """
    points = np.asarray(points, dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)

    # Triangle vertices: (F, 3)
    A = vertices[faces[:, 0]]
    B = vertices[faces[:, 1]]
    C = vertices[faces[:, 2]]

    N = points.shape[0]
    inside = np.zeros(N, dtype=bool)

    for start in range(0, N, chunk_size):
        P = points[start:start + chunk_size]          # (K,3)
        K = P.shape[0]

        # Vectors from each point to each triangle vertex: (K,F,3)
        a = A[None, :, :] - P[:, None, :]
        b = B[None, :, :] - P[:, None, :]
        c = C[None, :, :] - P[:, None, :]

        la = np.linalg.norm(a, axis=-1)
        lb = np.linalg.norm(b, axis=-1)
        lc = np.linalg.norm(c, axis=-1)

        # Numerator: a . (b x c)
        num = np.einsum('kfi,kfi->kf', a, np.cross(b, c))

        # Denominator: la*lb*lc + (a.b)*lc + (b.c)*la + (c.a)*lb
        ab = np.einsum('kfi,kfi->kf', a, b)
        bc = np.einsum('kfi,kfi->kf', b, c)
        ca = np.einsum('kfi,kfi->kf', c, a)
        den = la * lb * lc + ab * lc + bc * la + ca * lb

        # Solid angle of each triangle as seen from P: 2*atan2(num, den)
        omega = 2.0 * np.arctan2(num, den)            # (K,F)

        # Winding number = sum(omega) / (4*pi)
        w = omega.sum(axis=1) / (4.0 * np.pi)
        inside[start:start + K] = np.abs(w) > tol

    return inside

def _closest_point_on_triangle(p, a, b, c):
    """
    Vectorised closest-point-on-triangle (Ericson, Real-Time Collision Detection).
    p, a, b, c : (..., 3)
    Returns closest point (..., 3).
    """
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.einsum('...i,...i->...', ab, ap)
    d2 = np.einsum('...i,...i->...', ac, ap)

    bp = p - b
    d3 = np.einsum('...i,...i->...', ab, bp)
    d4 = np.einsum('...i,...i->...', ac, bp)

    cp = p - c
    d5 = np.einsum('...i,...i->...', ab, cp)
    d6 = np.einsum('...i,...i->...', ac, cp)

    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2

    denom = va + vb + vc
    # avoid division by zero for degenerate triangles
    safe = np.where(np.abs(denom) > 1e-30, denom, 1.0)
    v = vb / safe
    w = vc / safe

    # region masks
    out = np.empty(p.shape, dtype=p.dtype)

    # vertex A
    m = (d1 <= 0) & (d2 <= 0)
    out[m] = a[m]

    # vertex B
    m = (d3 >= 0) & (d4 <= d3)
    out[m] = b[m]

    # vertex C
    m = (d6 >= 0) & (d5 <= d6)
    out[m] = c[m]

    # edge AB
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = d1 / np.where(np.abs(d1 - d3) > 1e-30, d1 - d3, 1.0)
    out[m] = (a + t[..., None] * ab)[m]

    # edge AC
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = d2 / np.where(np.abs(d2 - d6) > 1e-30, d2 - d6, 1.0)
    out[m] = (a + t[..., None] * ac)[m]

    # edge BC
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-30,
                              (d4 - d3) + (d5 - d6), 1.0)
    out[m] = (b + t[..., None] * (c - b))[m]

    # interior
    m = ~(d1 <= 0) & ~(d2 <= 0) & ~((d3 >= 0) & (d4 <= d3)) & \
        ~((d6 >= 0) & (d5 <= d6)) & ~((vc <= 0) & (d1 >= 0) & (d3 <= 0)) & \
        ~((vb <= 0) & (d2 >= 0) & (d6 <= 0)) & \
        ~((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0))
    out[m] = (a + v[..., None] * ab + w[..., None] * ac)[m]

    return out


def _point_triangle_distance(p, a, b, c):
    """Distance from point(s) p to triangle(s) (a,b,c). Broadcasts."""
    cp = _closest_point_on_triangle(p, a, b, c)
    return np.linalg.norm(p - cp, axis=-1)


def _segment_segment_distance(p1, q1, p2, q2):
    """
    Closest distance between segment [p1,q1] and segment [p2,q2].
    All inputs (..., 3). Returns distances (...).
    """
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2

    a = np.einsum('...i,...i->...', d1, d1)
    e = np.einsum('...i,...i->...', d2, d2)
    f = np.einsum('...i,...i->...', d2, r)

    eps = 1e-30
    c = np.einsum('...i,...i->...', d1, r)
    b = np.einsum('...i,...i->...', d1, d2)
    denom = a * e - b * b

    # s along [p1,q1]
    s = np.where(denom > eps,
                 np.clip((b * f - c * e) / np.where(denom > eps, denom, 1.0), 0, 1),
                 0.0)
    # t along [p2,q2]
    t = (b * s + f) / np.where(e > eps, e, 1.0)
    t_clamped = np.clip(t, 0, 1)
    # recompute s for clamped t
    s = np.where(t != t_clamped,
                 np.clip((b * t_clamped - c) / np.where(a > eps, a, 1.0), 0, 1),
                 s)
    t = t_clamped

    c1 = p1 + s[..., None] * d1
    c2 = p2 + t[..., None] * d2
    return np.linalg.norm(c1 - c2, axis=-1)


def _triangle_triangle_distance(A0, A1, A2, B0, B1, B2):
    """
    Minimum distance between two triangles. Inputs (...,3). Returns (...).
    (Uses vertex-to-face and edge-to-edge distances — exact for non-intersecting
    triangles; intersecting triangles give 0 via edge-edge or vertex-face.)
    """
    d = np.full(A0.shape[:-1], np.inf)

    # vertices of A to triangle B
    for v in (A0, A1, A2):
        d = np.minimum(d, _point_triangle_distance(v, B0, B1, B2))
    # vertices of B to triangle A
    for v in (B0, B1, B2):
        d = np.minimum(d, _point_triangle_distance(v, A0, A1, A2))

    # edge-edge (9 pairs)
    ea = [(A0, A1), (A1, A2), (A2, A0)]
    eb = [(B0, B1), (B1, B2), (B2, B0)]
    for p1, q1 in ea:
        for p2, q2 in eb:
            d = np.minimum(d, _segment_segment_distance(p1, q1, p2, q2))

    return d

def _any_triangle_contact(verts_a, faces_a, verts_b, faces_b, tol=1e-6, chunk_size=256):
    """
    Return (True, (i, j)) if any triangle i of mesh A lies within `tol`
    of the surface of any triangle j of mesh B. Early-exits on first hit.
    Otherwise returns (False, None).
    """
    verts_a = np.asarray(verts_a, dtype=np.float64)
    verts_b = np.asarray(verts_b, dtype=np.float64)
    faces_a = np.asarray(faces_a, dtype=np.int64)
    faces_b = np.asarray(faces_b, dtype=np.int64)

    TA = verts_a[faces_a]          # (Fa, 3, 3)
    TB = verts_b[faces_b]          # (Fb, 3, 3)

    # --- Broad phase: KD-tree over B's vertices -------------------------
    # A triangle A can only be within tol of B if at least one of its
    # vertices is within tol + (max edge length of any B triangle) of
    # some B vertex. Use a generous radius so no candidate is missed.
    B_verts = TB.reshape(-1, 3)                    # all B vertices
    tree = cKDTree(B_verts)

    # max diameter of any B triangle -> upper bound on how far a point
    # touching B can be from a B vertex
    b_edge = np.stack([TB[:, 1] - TB[:, 0],
                       TB[:, 2] - TB[:, 1],
                       TB[:, 0] - TB[:, 2]], axis=1)  # (Fb,3,3)
    b_diam = np.linalg.norm(b_edge, axis=-1).max()    # scalar

    # For each triangle of A, gather candidate B triangles via each vertex
    # We iterate in chunks over A to keep memory bounded.
    Fa = TA.shape[0]
    for start in range(0, Fa, chunk_size):
        end = min(start + chunk_size, Fa)
        A_chunk = TA[start:end]                   # (k, 3, 3)
        k = A_chunk.shape[0]

        # Build candidate pairs by querying each A vertex
        cand_pairs = []   # list of (local_a_idx, b_face_idx) arrays
        for vi in range(3):
            pts = A_chunk[:, vi, :]               # (k, 3)
            # radius: tol + b_diam (any B vertex that could touch this point)
            idxs = tree.query_ball_point(pts, r=tol + b_diam)
            for local_i, nb in enumerate(idxs):
                if nb:
                    b_faces = np.unique(np.asarray(nb) // 3)
                    cand_pairs.append((local_i, b_faces))
        if not cand_pairs:
            continue

        # Deduplicate candidate (a_local, b_face) pairs
        a_idx = np.concatenate([np.full(len(bf), la)
                                for la, bf in cand_pairs])
        b_idx = np.concatenate([bf for _, bf in cand_pairs])
        pair_code = a_idx.astype(np.int64) * TB.shape[0] + b_idx
        uniq = np.unique(pair_code)
        a_idx = (uniq // TB.shape[0]).astype(np.int64)
        b_idx = (uniq % TB.shape[0]).astype(np.int64)

        # Narrow phase: triangle-triangle distance
        A0 = A_chunk[a_idx, 0]
        A1 = A_chunk[a_idx, 1]
        A2 = A_chunk[a_idx, 2]
        B0 = TB[b_idx, 0]
        B1 = TB[b_idx, 1]
        B2 = TB[b_idx, 2]

        dists = _triangle_triangle_distance(A0, A1, A2, B0, B1, B2)

        hits = np.nonzero(dists <= tol)[0]
        if hits.size:
            h = hits[0]
            return True, (start + int(a_idx[h]), int(b_idx[h]))

    return False, None

def _winding_number(mesh_vertices, mesh_faces, point) -> float:
    """Generalized winding number (solid angle sum). >0.5 => inside."""
    v = mesh_vertices[mesh_faces]           # (F,3,3)
    a = v[:, 0] - point
    b = v[:, 1] - point
    c = v[:, 2] - point

    la = np.linalg.norm(a, axis=1)
    lb = np.linalg.norm(b, axis=1)
    lc = np.linalg.norm(c, axis=1)

    num = np.einsum('ij,ij->i', a, np.cross(b, c))
    den = (la * lb * lc
           + np.einsum('ij,ij->i', a, b) * lc
           + np.einsum('ij,ij->i', b, c) * la
           + np.einsum('ij,ij->i', c, a) * lb)
    return np.sum(np.arctan2(num, den)) / (2.0 * np.pi)

def _is_inside_wn(mesh_vertices, mesh_faces, point, thresh=0.5) -> bool:
    return abs(_winding_number(mesh_vertices, mesh_faces, point)) > thresh
