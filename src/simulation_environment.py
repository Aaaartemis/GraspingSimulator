# import libraries
import math
import numpy as np
import pybullet as p
import pybullet_data

from objects import get_object


class SimulationEnvironment:
    """
    High-level wrapper around a PyBullet simulation used for robotic
    grasping experiments.

    This class sets up and manages the physics world, including gravity,
    ground plane, camera, and object loading. It also handles creation
    and removal of constraints that "levitate" objects at a specified
    start position, and exposes a simple step interface for manual
    simulation control.

    Parameters
    ----------
    Start_Pos : np.ndarray, optional
        Initial 3D position at which objects are spawned and constrained
        in the scene. Defaults to [0, 0, 0.05].

    Attributes
    ----------
    URDF_MAP : dict
        Mapping from logical object names (e.g. "cube", "sphere") to their
        URDF filenames and default grasp target positions.
    start_pos : np.ndarray
        Position used as the constraint anchor and default spawn location
        for loaded objects.
    cid : int
        Connection ID returned by PyBullet when connecting to the physics
        server (shared memory or direct).
    id : int or None
        PyBullet body ID of the currently loaded object, or None if no object
        is loaded.
    constraint_id : int
        ID of the active constraint on the object, or -1 if no constraint
        is currently applied.
    is_running : bool
        Flag indicating whether the environment is considered active and
        should continue stepping the simulation.
    current_object : GraspableObject or None
        Reference to the logical object (from objects.py) that is currently
        loaded in the simulation, if any.
    """

    # Map object names to their PyBullet URDF files and grasp targets for each object
    URDF_MAP = {
        "cube": [
            "cube_small.urdf",
            np.array([0, 0, 0.05]),
            np.array([0, 0, 0.1]),
        ],
        "sphere": [
            "sphere_small.urdf",
            np.array([0, 0, 0.025]),
            np.array([0, 0, 0.1]),
        ],
    }

    def __init__(self, Start_Pos=np.array([0, 0, 0.05])):
        self.start_pos = Start_Pos

        # connect to pybullet
        self.cid = p.connect(p.SHARED_MEMORY)
        if self.cid < 0:
            p.connect(p.DIRECT)

        self.id = None
        self.constraint_id = -1      # 🔹 NEW: track constraint safely
        self.is_running = True

        self.current_object = None   # 🔹 NEW: will hold a GraspableObject

        self.setup()

    def setup(self):
        """
        Set up the PyBullet environment with gravity, a ground plane, and
        an initial debug camera view.
        """
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(0, 0, -10)
        p.setRealTimeSimulation(0)  # Manual stepping is preferred
        p.loadURDF("plane.urdf")

        # Initial camera setup
        self.update_camera(z=2, yaw_angle=1)

    def constraint(self, force=10.1):
        """
        Create a fixed constraint to hold the current object at the start
        position with an optional maximum constraint force.
        """
        # add levitation to object
        self.constraint_id = p.createConstraint(
            parentBodyUniqueId=self.id,
            parentLinkIndex=-1,
            childBodyUniqueId=-1,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0, 0, 0],
            childFramePosition=self.start_pos,
            childFrameOrientation=[0, 0, 0],
        )
        p.changeConstraint(self.constraint_id, maxForce=force)

    def remove_constraint(self):
        """
        Safely remove the currently active constraint, returning True if one
        existed and was removed, or False otherwise.
        """
        # Safely removes the active constraint
        if self.constraint_id != -1:
            p.removeConstraint(self.constraint_id)
            self.constraint_id = -1
            return True
        return False

    def load_object(
        self,
        object_name="cube",
        orientation=[0, 0, 0, 1],
        sim_object=None,
    ):
        """
        Load an object into the environment.

        Parameters
        ----------
        object_name : str
            Name used by objects.get_object(...) if sim_object is not given.
        orientation : list[float]
            Either Euler [roll, pitch, yaw] or quaternion [x, y, z, w].
        sim_object : GraspableObject, optional
            If provided, this object instance is used directly.

        Returns
        -------
        int
            The PyBullet body ID of the loaded object.
        """
        pos = self.start_pos

        # If no object instance was passed, create one from its name
        if sim_object is None:
            sim_object = get_object(object_name)

        # Remember which logical object is loaded
        self.current_object = sim_object
        urdf_file = sim_object.urdf_file

        # Accept both Euler and quaternion inputs
        quat_orientation = (
            p.getQuaternionFromEuler(orientation[:3])
            if len(orientation) == 3
            else orientation
        )

        self.id = p.loadURDF(
            urdf_file,
            pos,
            quat_orientation,
            globalScaling=1.0,
        )
        self.constraint()
        return self.id

    def update_camera(self, z, yaw_angle):
        """
        Update the debug visualizer camera to look at the scene from a given
        height and yaw angle.
        """
        p.resetDebugVisualizerCamera(
            cameraDistance=1,
            cameraYaw=50 + (yaw_angle * 180 / math.pi),
            cameraPitch=-40,
            cameraTargetPosition=[1, 0.3, z],
        )

    def step(self):
        """
        Advance the physics simulation by one PyBullet step.
        """
        p.stepSimulation()

    def disconnect(self):
        """
        Disconnect from the PyBullet physics server and release resources.
        """
        p.disconnect()
