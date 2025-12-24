# import libraries
import numpy as np
from scipy.spatial.transform import Rotation as R


radius = 2.0


class GeneratePoints:
    """
    Utility class for generating 3D approach points and orientations around
    a grasp target on a sphere of given radius.

    This class samples points approximately uniformly over the upper
    hemisphere, applies optional positional and orientation noise, and
    computes quaternions that orient the gripper to face a specified
    grasp target. It supports different gripper types, which determine
    how the local axes are aligned in the resulting rotation matrix.

    Parameters
    ----------
    radius : float, optional
        Radius of the sphere on which approach points are sampled. By
        default this uses the module-level `radius` constant.
    Grasp_Target : array_like, optional
        3D Cartesian position of the target that the gripper should
        point toward when computing orientations.
    gripper_type : str, optional
        Identifier for the type of gripper (e.g. "2" for two-fingered),
        used to decide how the gripper frame is constructed from the
        computed basis vectors.

    Attributes
    ----------
    radius : float
        Radius used when sampling points on the sphere.
    Grasp_Target : np.ndarray or None
        Target position toward which the generated orientations point.
    type : str or None
        Gripper type tag that controls the arrangement of axes in the
        rotation matrix.
    """

    def __init__(self, radius=radius, Grasp_Target=None, gripper_type=None):
        self.radius = radius
        self.Grasp_Target = Grasp_Target
        self.type = gripper_type

    def point_towards_target(self, x, y, z, noise=1):
        """
        Compute a quaternion that orients a gripper at (x, y, z) to face the
        grasp target, with optional rotational noise.
        """
        
        target = self.Grasp_Target
        pos = np.array([x, y, z])

        # Direction from gripper to origin (X-axis)
        forward = target - pos
        forward /= np.linalg.norm(forward)

        # Defines 'up' and make sure it's not parallel to forward
        up_guess = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(forward, up_guess)) > 0.95:
            up_guess = np.array([0.0, 1.0, 0.0])

        # right (Y-axis) + true up (Z-axis) using Gram-Schmidt
        right = np.cross(up_guess, forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)  # true up vector

        # Compose rotation matrix
        if self.type == "2":
            rot_matrix = np.column_stack((forward, right, up))
        else:
            rot_matrix = np.column_stack((up, right, forward))

        # Ensures right-handedness
        if np.linalg.det(rot_matrix) < 0:
            rot_matrix[:, 1] *= -1

        initial_rotation = R.from_matrix(rot_matrix)

        if noise > 0:
            noise_orn = np.random.uniform(-noise, noise)
            new_rotation = R.from_rotvec(np.array([0.4, 0.1, 0.1]) * noise_orn)
            final_rotation = initial_rotation * new_rotation
        else:
            final_rotation = initial_rotation

        quat = final_rotation.as_quat()  # [x, y, z, w]
        return quat

    def sample_spherical(
        self,
        n_points=400,
        radius=radius,
        noise=None,
        orn_noise=None,
    ):
        """
        Sample points on the upper hemisphere of a sphere and return their
        perturbed positions along with orientation quaternions.
        """
        # uniform distribution
        indices = np.arange(0, n_points, dtype=float) + 0.5
        phi = np.arccos(1 - 2 * indices / n_points)  # polar angle
        theta = np.pi * (1 + 5 ** 0.5) * indices     # golden-angle spiral

        # generates random noise values
        if noise > 0:
            phi = phi + np.random.uniform(-noise, noise, n_points)
            theta = theta + np.random.uniform(-noise, noise, n_points)
            phi = np.clip(phi, 0, np.pi)

        # Keep only upper hemisphere (z > 0)
        mask = phi < np.pi / 2
        phi, theta = phi[mask], theta[mask]
        n_masked = len(phi)

        x = (radius * np.sin(phi) * np.cos(theta))
        y = (radius * np.sin(phi) * np.sin(theta)) 
        z = (radius * np.cos(phi)) + self.Grasp_Target[2]

        # add noise to radius
        noise_r = 1.5

        # small perturbation around the ideal radius
        r_scale = np.random.uniform(
            1.0 - (noise_r / 10),
            1.0 + (noise_r / 10),
            n_masked,
        )

        x_scaled = (r_scale * x)
        y_scaled = (r_scale * y) 
        z_scaled = (r_scale * z) 

        

        orientations = []

        # Calculate orientations for all points
        for i in range(len(x)):
            orientations.append(
                self.point_towards_target(
                    x[i],
                    y[i],
                    z[i],
                    noise=orn_noise,
                )
            )

        return x_scaled, y_scaled, z_scaled, orientations
