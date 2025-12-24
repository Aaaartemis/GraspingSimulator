# import libraries
import pybullet as p
from scipy.spatial.transform import Rotation as R
import numpy as np
import os
import inspect
from abc import ABC, abstractmethod


radius = 2  # used by ThreeFinger.move_grip


class Gripper(ABC):
    """
    Abstract base class for all grippers in the simulation.

    This class provides shared state and common utility methods for gripper
    implementations, including references to the simulation environment,
    PyBullet body and constraint IDs, and the gripper's current pose and
    grasp target. Subclasses implement the actual URDF loading and any
    gripper-specific control behaviour, while reusing the generic motion,
    lifting, settling, cleanup, and contact-checking logic defined here.

    Parameters
    ----------
    sim_env : SimulationEnvironment
        The simulation environment managing physics stepping and object
        loading in PyBullet.
    start_pos : array_like
        Initial Cartesian position of the gripper base in world coordinates
        (typically a 3-element list or NumPy array).
    start_orn : array_like
        Initial orientation of the gripper base, expressed as a quaternion
        [x, y, z, w] in world coordinates.
    grasp_target : array_like, optional
        Desired 3D grasp target position relative to the world frame that
        is used by higher-level methods when approaching an object.

    Attributes
    ----------
    sim_env : SimulationEnvironment
        Reference to the simulation environment used for stepping the physics.
    gripper_id : int or None
        Unique PyBullet body ID of the loaded gripper, or None if not loaded.
    constraint_id : int or None
        ID of the fixed constraint attaching the gripper, or None if none
        is currently active.
    gripper_pos : np.ndarray
        Current base position used to initialise and constrain the gripper.
    gripper_orn : np.ndarray
        Current base orientation used to initialise and constrain the gripper.
    target : np.ndarray or None
        Grasp target position associated with this gripper, if provided.
    """

    def __init__(self, sim_env, start_pos, start_orn, grasp_target=None):
        """
        Initialise a generic gripper with its simulation environment, pose,
        and optional grasp target used for approach and alignment.
        """
        # Common attributes used by both grippers
        self.sim_env = sim_env
        self.gripper_id = None
        self.constraint_id = None
        self.gripper_pos = start_pos
        self.gripper_orn = start_orn

        # Generic target attribute (alias for object/grasp target)
        self.target = grasp_target

    @abstractmethod
    def _load(self):
        """
        Load the gripper URDF into PyBullet and create any required fixed
        constraints; must be implemented by subclasses.
        """
        pass

    def _move_logic(self, disp_vec, steps, grasp=False, force=0):
        """
        Move the gripper along a linear displacement trajectory over a number
        of simulation steps, optionally allowing subclasses to apply grasp
        forces when `grasp` is True.
        """
        current_pos, _ = p.getBasePositionAndOrientation(self.gripper_id)
        start_pos = np.array(current_pos)
        disp_vec = np.array(disp_vec)  # position

        for i in range(steps):
            # Linear interpolation
            t = (i + 1) / steps
            current_disp = disp_vec * t
            current_pos = start_pos + current_disp

            # current orientation
            _, orn = p.getBasePositionAndOrientation(self.gripper_id)

            # Updates constraint to move gripper
            p.changeConstraint(
                self.constraint_id,
                jointChildPivot=current_pos,
                jointChildFrameOrientation=orn,
                maxForce=force,
            )

            if grasp:
                # which joints are used is still defined in each subclass
                # by overriding methods that call this helper.
                pass  # no joint action here, grasping handeled differently

            self.sim_env.step()

    def lift(self, z, steps=300):
        """
        Lift the gripper vertically by z units using the shared linear
        motion helper with a constant constraint force.
        """
        target = np.array([0, 0, z])
        self._move_logic(target, steps, force=500)

    def wait_for_settle(self, steps):
        """
        Advance the simulation for a fixed number of steps to allow bodies
        to settle after a motion or grasp command.
        """
        for _ in range(steps):
            self.sim_env.step()

    def cleanup(self):
        """
        Remove the current gripper constraint and body from the simulation so
        that the next grasp attempt starts from a clean state.
        """
        if self.constraint_id is not None:
            p.removeConstraint(self.constraint_id)
        if self.gripper_id is not None:
            p.removeBody(self.gripper_id)
            self.gripper_id = None
            self.constraint_id = None

    def check_grip(self, obj_id, steps=720):
        """
        Check whether the object remains in contact with the gripper for a
        number of simulation steps, returning 1 for success and 0 if it drops.
        """
        success = 1  # Assume success to begin

        for i in range(steps):
            p.stepSimulation()  # Advance simulation

            # get contact points between gripper and object
            c_points = p.getContactPoints(bodyA=obj_id, bodyB=self.gripper_id)

            if len(c_points) == 0:
                # if no contact points then dropped. Fail-fast.
                success = 0
                print(f"FAILED: Object dropped at step {i + 1}/{steps}.")
                break  # Immediately stop and return failure

        return success


class PR2Gripper(Gripper):
    """
    Concrete implementation of a two-finger PR2 gripper.

    This class wraps the PR2 parallel gripper used in the simulation. It
    handles loading the PR2-specific URDF, initial joint configuration, and
    creation of a fixed base constraint. In addition to the shared behaviour
    from :class:`Gripper`, it overrides the motion helper to command the
    closing of finger joints during lifting and provides convenience methods
    for approaching, opening, and closing around objects.

    Parameters
    ----------
    sim_env : SimulationEnvironment
        The simulation environment that manages physics stepping and object
        interactions in PyBullet.
    start_pos : array_like
        Initial base position of the PR2 gripper in world coordinates.
    start_orn : array_like
        Initial base orientation of the PR2 gripper as a quaternion
        [x, y, z, w] in world coordinates.
    Grasp_Target : array_like, optional
        Target point in 3D space that the gripper is intended to approach
        and grasp; typically defined by the object being manipulated.

    Attributes
    ----------
    target : np.ndarray or None
        Grasp target position passed in at construction time.
    gripper_id : int or None
        PyBullet body ID of the loaded PR2 gripper, set in `_load`.
    constraint_id : int or None
        ID of the fixed constraint anchoring the PR2 gripper, set in `_load`.
    gripper_pos : np.ndarray
        Current base position of the PR2 gripper used for constraint updates.
    gripper_orn : np.ndarray
        Current base orientation of the PR2 gripper used for constraint updates.
    """

    def __init__(self, sim_env, start_pos, start_orn, Grasp_Target=None):
        """
        Create a PR2 gripper at the given pose and register it with the
        simulation environment, storing the target point used for grasping.
        """
        # Defining self attributs
        self.target = Grasp_Target
        self.sim_env = sim_env
        self.gripper_id = None
        self.constraint_id = None
        self.gripper_pos = start_pos
        self.gripper_orn = start_orn

        # Initialize base class
        super().__init__(sim_env, start_pos, start_orn, grasp_target=Grasp_Target)

        self._load()
        self.wait_for_settle(30)  # Initial wait for physics to settle

    def _load(self):
        """
        Load the PR2 gripper URDF and create a fixed constraint that anchors
        the gripper base at the specified start position and orientation.
        """
        self.gripper_id = p.loadURDF(
            "pr2_gripper.urdf",
            basePosition=self.gripper_pos,
            baseOrientation=self.gripper_orn,
        )

        # Initialize open joint positions
        joint_positions = [0.550569, 0.0, 0.549657, 0.0]
        for i, pos in enumerate(joint_positions):
            p.resetJointState(self.gripper_id, i, pos)

        # Creating fixed constraint
        self.constraint_id = p.createConstraint(
            parentBodyUniqueId=self.gripper_id,
            parentLinkIndex=-1,
            childBodyUniqueId=-1,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0, 0, 0],
            childFramePosition=self.gripper_pos,
            childFrameOrientation=self.gripper_orn,
        )
        p.changeConstraint(self.constraint_id, maxForce=500)

    def lift(self, z, steps=300):
        """
        Lift behaviour for the PR2 gripper, moving upwards while continuously
        applying grasp forces on the closing finger joints.
        """
        target = np.array([0, 0, z])
        # Keep grasp=True so joints [0, 2] are commanded while lifting
        self._move_logic(target, steps, grasp=True, force=500)

    def _move_logic(self, disp_vec, steps, grasp=False, force=0):
        """
        Override of the base motion helper that optionally commands PR2 finger
        joints [0, 2] to close while the gripper moves along a linear path.
        """
        current_pos, _ = p.getBasePositionAndOrientation(self.gripper_id)
        start_pos = np.array(current_pos)
        disp_vec = np.array(disp_vec)  # position

        for i in range(steps):
            # Linear interpolation
            t = (i + 1) / steps
            current_disp = disp_vec * t
            current_pos = start_pos + current_disp

            # current orientation
            _, orn = p.getBasePositionAndOrientation(self.gripper_id)

            # Updates constraint to move gripper
            p.changeConstraint(
                self.constraint_id,
                jointChildPivot=current_pos,
                jointChildFrameOrientation=orn,
                maxForce=force,
            )

            if grasp:
                for joint in [0, 2]:
                    p.setJointMotorControl2(
                        self.gripper_id,
                        joint,
                        p.POSITION_CONTROL,
                        targetPosition=0.2,
                        maxVelocity=1,
                        force=30,
                    )

            self.sim_env.step()  # stepwise simulation

    def approach_object(self, approach_offset=0.3, steps=120):
        """
        Move the gripper forward along its local x-axis toward the object
        until the desired grasp plane, offset by `approach_offset`, is reached.
        """
        current_pos, orn = p.getBasePositionAndOrientation(self.gripper_id)
        start = np.array(current_pos)

        initial_rot = R.from_quat(orn)

        rot_mat = initial_rot.as_matrix()
        dirn = -(rot_mat[:, 0])

        # Calculate the distance needed to travel along the gripper's X-axis
        target_vector = self.target - start

        # Total distance along the gripper's X-axis to reach the object's plane
        total_distance = np.dot(target_vector, dirn) + approach_offset

        # total displacement vector
        disp_vec = total_distance * dirn

        self._move_logic(disp_vec, steps, force=500)
        return disp_vec

    def close(self, force=30):
        """
        Close the PR2 gripper by applying a position-controlled command to
        the finger joints and then allowing the simulation to settle.
        """
        for joint in [0, 2]:
            p.setJointMotorControl2(
                self.gripper_id,
                joint,
                p.POSITION_CONTROL,
                targetPosition=0.2,
                maxVelocity=1,
                force=force,
            )
        self.wait_for_settle(100)  # Wait for fingers to fully close/grip

    def open(self, force=10):
        """
        Open the PR2 gripper by commanding the finger joints back to their
        open position and waiting for the motion to complete.
        """
        for joint in [0, 2]:
            p.setJointMotorControl2(
                self.gripper_id,
                joint,
                p.POSITION_CONTROL,
                targetPosition=0.0,
                maxVelocity=1,
                force=force,
            )
        self.wait_for_settle(100)  # Wait for fingers to open


class ThreeFinger(Gripper):
    """
    Concrete model of a three-finger SDH-style gripper.

    This gripper consists of three articulated fingers with multiple joints
    that can be grouped into grasp, preshape, and upper segments. The class
    extends :class:`Gripper` with SDH-specific loading, joint initialisation,
    and motion routines for approaching, closing, opening, and lifting while
    maintaining contact with grasped objects.

    Parameters
    ----------
    sim_env : SimulationEnvironment
        The simulation environment responsible for PyBullet stepping and
        managing scene objects.
    start_pos : array_like
        Initial base position of the three-finger gripper in world
        coordinates.
    start_orn : array_like
        Initial base orientation of the gripper as a quaternion [x, y, z, w].
    urdf_path : str, optional
        Relative or absolute path to the SDH gripper URDF file to be loaded
        into the simulation.
    Grasp_Target : array_like, optional
        Target point in 3D space that the gripper should move towards when
        executing the radial approach motion.

    Attributes
    ----------
    urdf_path : str
        Path to the URDF file used to instantiate the three-finger gripper.
    num_joints : int
        Number of joints present in the loaded gripper model.
    open : bool
        Flag indicating whether the gripper is currently considered open.
    Grasp_Target : np.ndarray or None
        Stored 3D grasp target used for radial approach.
    GRASP_JOINTS : list of int
        Indices of the main grasping joints in each finger.
    PRESHAPE_JOINTS : list of int
        Indices of the joints responsible for shaping the fingers prior to
        closing.
    UPPER_JOINTS : list of int
        Indices of the distal or upper finger joints in the kinematic chain.
    """

    GRASP_JOINTS = [1, 4, 7]
    PRESHAPE_JOINTS = [2, 5, 8]
    UPPER_JOINTS = [3, 6, 9]

    def __init__(
        self,
        sim_env,
        start_pos,
        start_orn,
        urdf_path="./grippers/threeFingers/sdh/sdh.urdf",
        Grasp_Target=None,
    ):
        """
        Create a three-finger gripper, load its URDF from the given path,
        and store the target point used for radial approach and grasping.
        """
        self.sim_env = sim_env
        self.urdf_path = urdf_path
        self.gripper_id = None
        self.constraint_id = None
        self.num_joints = 0
        self.gripper_pos = start_pos
        self.gripper_orn = start_orn
        self.open = True
        self.Grasp_Target = Grasp_Target

        # Initialize base class (sets the same values and self.target alias)
        super().__init__(sim_env, start_pos, start_orn, grasp_target=Grasp_Target)

        try:
            script_dir = os.path.dirname(
                os.path.abspath(inspect.getfile(inspect.currentframe()))
            )
        except TypeError:
            # Fallback for interactive environments
            script_dir = os.path.join(os.getcwd(), "..")

        self.urdf_path_file = os.path.join(script_dir, self.urdf_path)
        self._load()
        self.wait_for_settle(30)

    def _load(self):
        """
        Load the three-finger gripper URDF, set all joints to an open pose,
        and create a fixed constraint that anchors the gripper in the scene.
        """
        self.gripper_id = p.loadURDF(
            self.urdf_path_file,
            basePosition=self.gripper_pos,
            baseOrientation=self.gripper_orn,
            globalScaling=1,
            useFixedBase=False,
        )

        self.num_joints = p.getNumJoints(self.gripper_id)

        # Initialize open joint positions
        for i in range(self.num_joints):
            p.resetJointState(self.gripper_id, i, 0.0)  # ← Set to 0 (open)
            # Disable motors so joints stay in place
            p.setJointMotorControl2(
                self.gripper_id,
                i,
                p.VELOCITY_CONTROL,
                force=10,
            )

        p.setRealTimeSimulation(0)

        # set constraint
        self.constraint_id = p.createConstraint(
            parentBodyUniqueId=self.gripper_id,
            parentLinkIndex=-1,
            childBodyUniqueId=-1,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0, 0, 0],
            childFramePosition=self.gripper_pos,
            childFrameOrientation=self.gripper_orn,
        )
        p.changeConstraint(self.constraint_id, maxForce=500)

    def move_grip(self, approach_offset=0.26, radius=radius):
        """
        Move the three-finger gripper from its initial position toward the
        grasp target until the desired approach distance from the origin
        is reached.
        """
        start_pos = self.gripper_pos
        end_pos = self.Grasp_Target
        distance = radius - approach_offset
        steps = 200

        for interp_pos in np.linspace(start_pos, end_pos, steps):
            if distance > 0:
                p.changeConstraint(
                    self.constraint_id,
                    interp_pos,
                    jointChildFrameOrientation=self.gripper_orn,
                    maxForce=50,
                )
                pos, _ = p.getBasePositionAndOrientation(self.gripper_id)
                distance = (
                    np.sqrt(pos[0] ** 2 + pos[1] ** 2 + pos[2] ** 2)
                    - approach_offset
                )
            else:
                break
            p.stepSimulation()
            # time.sleep(0.01)

    def close(self):
        """
        Close the three-finger gripper by applying position-controlled
        commands to the grasp joints to wrap around the object.
        """
        for j in [1, 4]:
            p.setJointMotorControl2(
                self.gripper_id,
                j,
                p.POSITION_CONTROL,
                targetPosition=0.5,
                maxVelocity=1,
                force=11,
            )
        p.setJointMotorControl2(
            self.gripper_id,
            7,
            p.POSITION_CONTROL,
            targetPosition=0.5,
            maxVelocity=1,
            force=18,
        )

        for j in [2, 5]:
            p.setJointMotorControl2(
                self.gripper_id,
                j,
                p.POSITION_CONTROL,
                targetPosition=0.5,
                maxVelocity=1,
                force=11,
            )
        p.setJointMotorControl2(
            self.gripper_id,
            8,
            p.POSITION_CONTROL,
            targetPosition=0.5,
            maxVelocity=1,
            force=18,
        )

        self.wait_for_settle(500)
        self.open = False

    def close_and_lift(self):
        """
        Lift the object upward while continuously applying grasp forces on
        all active finger joints to maintain a stable hold.
        """
        start_pos, _ = p.getBasePositionAndOrientation(self.gripper_id)
        start_pos = np.array(start_pos)
        end_pos = np.array([0, 0, 1])
        steps = 200

        for interp_pos in np.linspace(start_pos, end_pos, steps):
            # Apply grasp continuously
            for j in [2, 5]:
                p.setJointMotorControl2(
                    self.gripper_id,
                    j,
                    p.POSITION_CONTROL,
                    targetPosition=0.5,
                    maxVelocity=1,
                    force=10,
                )
            p.setJointMotorControl2(
                self.gripper_id,
                8,
                p.POSITION_CONTROL,
                targetPosition=0.5,
                maxVelocity=1,
                force=20,
            )

            for j in [1, 4]:
                p.setJointMotorControl2(
                    self.gripper_id,
                    j,
                    p.POSITION_CONTROL,
                    targetPosition=0.5,
                    maxVelocity=1,
                    force=10,
                )
            p.setJointMotorControl2(
                self.gripper_id,
                7,
                p.POSITION_CONTROL,
                targetPosition=0.5,
                maxVelocity=1,
                force=20,
            )

            # Move hand incrementally
            p.changeConstraint(
                self.constraint_id,
                interp_pos,
                jointChildFrameOrientation=self.gripper_orn,
                maxForce=50,
            )

            p.stepSimulation()
            # time.sleep(0.01)

        self.open = False

    def open_gripper(self):
        """
        Gradually open all fingers by stepping the joints toward smaller
        angles until they reach an open configuration or a safety limit.
        """
        closed, iteration = True, 0
        while closed and not self.open:
            joints = self.get_joint_positions()
            closed = False
            for k in range(self.num_joints):
                if k in [2, 5, 8] and joints[k] >= 0.9:
                    self._apply_joint_command(k, joints[k] - 0.05)
                    closed = True
                elif k in [3, 6, 9] and joints[k] <= 0.9:
                    self._apply_joint_command(k, joints[k] - 0.05)
                    closed = True
                elif k in [1, 4, 7] and joints[k] <= 0.9:
                    self._apply_joint_command(k, joints[k] - 0.05)
                    closed = True
            iteration += 1
            if iteration > 10000:
                break
            p.stepSimulation()
        self.open = True

    def _apply_joint_command(self, joint, target):
        """
        Apply a position-control motor command to the specified joint with
        the given target angle and a fixed velocity and force.
        """
        p.setJointMotorControl2(
            self.gripper_id,
            joint,
            p.POSITION_CONTROL,
            targetPosition=target,
            maxVelocity=2,
            force=5,
        )

    def get_joint_positions(self):
        """
        Return the current angular position of every joint in the gripper as
        a list of scalar values.
        """
        return [
            p.getJointState(self.gripper_id, i)[0]
            for i in range(self.num_joints)
        ]
