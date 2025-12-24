from abc import ABC, abstractmethod
from typing import Dict
import numpy as np


class GraspableObject(ABC):
    """
    Abstract base class for all graspable objects in the simulation.

    Each object stores its logical name, URDF file path, per-gripper grasp
    target positions, and orientation noise values. Gripper types are
    represented as strings (e.g. "2" for two-fingered, "3" for three-fingered)
    and are used to index into the internal dictionaries.

    Parameters
    ----------
    name : str
        Logical name of the object (e.g. "cube", "sphere") used in the
        registry and for building data filenames.
    urdf_file : str
        URDF filename used by PyBullet to load the object into the simulation.
    grasp_targets : dict[str, np.ndarray]
        Mapping from gripper type string to a 3D Cartesian grasp target
        position for that object.
    orientation_noise : dict[str, float]
        Mapping from gripper type string to a scalar representing the
        magnitude of orientation noise to apply during sampling.

    Attributes
    ----------
    _name : str
        Internal storage of the object name.
    _urdf_file : str
        Internal storage of the URDF filename.
    _grasp_targets : dict[str, np.ndarray]
        Dictionary of grasp targets keyed by gripper type.
    _orientation_noise : dict[str, float]
        Dictionary of orientation noise values keyed by gripper type.
    """

    # Map gripper_type -> filename suffix for data
    _DATA_SUFFIX_MAP: Dict[str, str] = {
        "2": "_2fingered_grasp_data.csv",
        "3": "_3fingered_grasp_data.csv",
    }

    def __init__(
        self,
        name: str,
        urdf_file: str,
        grasp_targets: Dict[str, np.ndarray],
        orientation_noise: Dict[str, float],
    ) -> None:
        """
        Initialise a GraspableObject with its name, URDF file, grasp targets,
        and per-gripper orientation noise values.
        """
        self._name = name
        self._urdf_file = urdf_file
        self._grasp_targets = grasp_targets
        self._orientation_noise = orientation_noise

    @property
    def name(self) -> str:
        """Return the logical name of the object (e.g. 'cube')."""
        return self._name

    @property
    def urdf_file(self) -> str:
        """Return the URDF filename associated with this object."""
        return self._urdf_file

    def get_grasp_target(self, gripper_type: str) -> np.ndarray:
        """
        Return the 3D grasp target position for the specified gripper type.
        """
        try:
            return self._grasp_targets[gripper_type]
        except KeyError as exc:
            raise ValueError(
                f"Grasp target for gripper type '{gripper_type}' "
                f"not defined for object '{self._name}'."
            ) from exc

    def get_orientation_noise(self, gripper_type: str) -> float:
        """
        Return the orientation noise value for this object and gripper type.
        """
        try:
            return self._orientation_noise[gripper_type]
        except KeyError as exc:
            raise ValueError(
                f"Orientation noise for gripper type '{gripper_type}' "
                f"not defined for object '{self._name}'."
            ) from exc

    def get_data_filename(self, gripper_type: str) -> str:
        """
        Build and return the CSV filename for this object and gripper type.
        """
        try:
            suffix = self._DATA_SUFFIX_MAP[gripper_type]
        except KeyError as exc:
            raise ValueError(
                f"No data-file suffix defined for gripper type "
                f"'{gripper_type}'."
            ) from exc
        return f"{self._name}{suffix}"

    @abstractmethod
    def default_start_height(self) -> float:
        """
        Return a sensible default start height (z-position) for this object.
        """
        raise NotImplementedError


class CubeObject(GraspableObject):
    """
    Small cube object with predefined URDF, grasp targets, and noise.

    This class encodes the configuration for a small cube used in the
    simulation, including its URDF file name, per-gripper grasp target
    positions, and orientation noise magnitudes tuned for cube grasps.

    Parameters
    ----------
    None
        The cube object is created with fixed, hard-coded parameters.

    Attributes
    ----------
    Inherited from GraspableObject
        name : "cube"
        urdf_file : "cube_small.urdf"
        _grasp_targets : dict[str, np.ndarray]
            Grasp targets for 2- and 3-fingered grippers.
        _orientation_noise : dict[str, float]
            Orientation noise values for 2- and 3-fingered grippers.
    """

    def __init__(self) -> None:
        grasp_targets = {
            # These match SimulationEnvironment.URDF_MAP["cube"][1:]
            "2": np.array([0.0, 0.0, 0.025]),
            "3": np.array([0.0, 0.0, 0.10]),
        }

        orientation_noise = {
            "2": 0.22,
            "3": 0.95,
        }

        super().__init__(
            name="cube",
            urdf_file="cube_small.urdf",
            grasp_targets=grasp_targets,
            orientation_noise=orientation_noise,
        )

    def default_start_height(self) -> float:
        """Return the default starting height for the cube."""
        return 0.05


class SphereObject(GraspableObject):
    """
    Small sphere object with predefined URDF, grasp targets, and noise.

    This class encodes the configuration for a small sphere used in the
    simulation, including its URDF file name, per-gripper grasp target
    positions, and orientation noise magnitudes tuned for spherical grasps.

    Parameters
    ----------
    None
        The sphere object is created with fixed, hard-coded parameters.

    Attributes
    ----------
    Inherited from GraspableObject
        name : "sphere"
        urdf_file : "sphere_small.urdf"
        _grasp_targets : dict[str, np.ndarray]
            Grasp targets for 2- and 3-fingered grippers.
        _orientation_noise : dict[str, float]
            Orientation noise values for 2- and 3-fingered grippers.
    """

    def __init__(self) -> None:
        grasp_targets = {
            "2": np.array([0.0, 0.0, 0.05]),
            "3": np.array([0.0, 0.0, 0.10]),
        }

        orientation_noise = {
            "2": 0.12,
            "3": 0.47,
        }

        super().__init__(
            name="sphere",
            urdf_file="sphere_small.urdf",
            grasp_targets=grasp_targets,
            orientation_noise=orientation_noise,
        )

    def default_start_height(self) -> float:
        """Return the default starting height for the sphere."""
        return 0.05


_OBJECT_REGISTRY = {
    "cube": CubeObject,
    "sphere": SphereObject,
}


def get_object(object_name: str) -> GraspableObject:
    """
    Create and return a GraspableObject instance matching the given name.
    """
    key = object_name.lower()
    try:
        return _OBJECT_REGISTRY[key]()
    except KeyError as exc:
        raise ValueError(
            f"Unknown object '{object_name}'. "
            f"Available objects: {list(_OBJECT_REGISTRY.keys())}"
        ) from exc
