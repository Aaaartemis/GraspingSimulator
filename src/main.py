# import libraries

import argparse
import pybullet as p
import pandas as pd
import numpy as np
import joblib  
import os

# import classes
import simulation_environment as sim_env
import Classifier.classifier as clf
import point_generator as pg
from grippers import PR2Gripper, ThreeFinger
from objects import get_object  


# Configuration Constants
radius = 2.0
Start_Pos_2fingered = np.array([0, 0, 0.05])  # start pos of object
Start_Pos_3fingered = np.array([0, 0, 0.1])   # start pos of object

#  only keep a mapping from gripper type to start position
gripper_start_pos = {
    "2": Start_Pos_2fingered,
    "3": Start_Pos_3fingered,
}


def pick_gripper(sim_obj, gripper_type):
    """
    Build and return the point generator, orientation noise, and grasp target
    for a given gripper type using the GraspableObject interface.
    """
    target = sim_obj.get_grasp_target(gripper_type)
    points = pg.GeneratePoints(
        radius=radius,
        Grasp_Target=target,
        gripper_type=gripper_type,
    )

    orn_noise = sim_obj.get_orientation_noise(gripper_type)

    return points, orn_noise, target


def make_environment(gripper_type):
    """
    Create and return a SimulationEnvironment with a start position chosen
    according to the specified gripper type.
    """
    start = gripper_start_pos[gripper_type]
    env = sim_env.SimulationEnvironment(Start_Pos=start)
    return env


def main():
    """
    Parse command-line arguments, generate grasp data or load it, and then
    either simulate grasps to create a dataset or train and evaluate the
    Random Forest classifier on existing data.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--object_name",
        type=str,
        default="cube",
        help="Name of the object to be loaded",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=200,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--gripper_type",
        type=str,
        default="2",
        help="Type of gripper (2 for two-fingered, 3 for three-fingered)",
    )
    parser.add_argument(
        "--train_classifier",
        action="store_true",
        help="Run with classifier",
    )
    parser.add_argument(
        "--generate_points",
        action="store_true",
        help="Run without classifier to just generate points",
    )

    parser.add_argument(
        "--test_classifier",
        action="store_true",
        help="Load a trained classifier and run the test step only",  
    )

    # specify object to be loaded
    args = parser.parse_args()
    object_name = args.object_name.lower()
    gripper_type = args.gripper_type

    # get the logical object once
    try:
        sim_obj = get_object(object_name)
    except ValueError:
        print(
            f"Error: Invalid object name '{object_name}'. "
            f"Use 'cube' or 'sphere'."
        )
        return

    # filename comes from the object 
    # filename comes from the object 
    try:
        raw_filename = sim_obj.get_data_filename(gripper_type)
    except ValueError:
        print(
            f"Error: Invalid gripper type '{gripper_type}'. "
            f"Please enter '2' or '3'."
        )
        return

    # redirect saving to a subfolder (e.g., /generated_data)
    save_folder = "generated_data"
    os.makedirs(save_folder, exist_ok=True)

    filename = os.path.join(save_folder, raw_filename)

    # environment + point generator setup
    try:
        env = make_environment(gripper_type)
        points, orn_noise, target = pick_gripper(sim_obj, gripper_type)
    except (KeyError, ValueError):
        print("enter valid simulation info")
        return

    # Generate positions and orientations
    xi, yi, zi, orientations = points.sample_spherical(
        n_points=(args.num_samples * 2),
        radius=radius,
        noise=0.1,
        orn_noise=orn_noise,
    )
    success_output = []
    data = None

    if args.generate_points:
        # Loop through all generated approach points
        for j in range(len(xi)):
            # Define gripper position and orientation for this attempt
            gripper_pos = [xi[j], yi[j], zi[j]]
            gripper_orientation = orientations[j]

            # Load the object fresh for each attempt
            obj_id = env.load_object(
                orientation=[0, 0, 0],
                object_name=object_name,
            )

            # Load gripper depending on type
            if gripper_type == "2":
                gripper = PR2Gripper(
                    env,
                    gripper_pos,
                    gripper_orientation,
                    Grasp_Target=target,
                )
                print(f" --- Starting Grasp Attempt {j + 1}/{len(xi)} --- ")

                # Approach object
                gripper.approach_object(approach_offset=0.3, steps=150)
                gripper.wait_for_settle(120)

                # Close gripper
                gripper.close()
                gripper.wait_for_settle(120)

                # Remove constraint on object
                env.remove_constraint()

                # Lift object
                gripper.lift(1.0, steps=350)
                gripper.wait_for_settle(120)

                output = gripper.check_grip(obj_id)
                success_output.append(output)
                print(success_output)

                # Cleanup
                gripper.cleanup()
                p.removeBody(env.id)
                env.id = None

            elif gripper_type == "3":
                gripper = ThreeFinger(
                    env,
                    gripper_pos,
                    gripper_orientation,
                    Grasp_Target=target,
                )
                print(
                    f"--- Starting Grasp Attempt {j + 1}/{len(xi)} "
                    f"from {gripper_pos[:2]} ---"
                )
                gripper.wait_for_settle(120)

                gripper.open = False
                gripper.open_gripper()
                gripper.wait_for_settle(120)

                gripper.move_grip()
                gripper.wait_for_settle(120)

                gripper.close()
                gripper.wait_for_settle(120)

                # Lift object
                gripper.close_and_lift()
                gripper.wait_for_settle(120)

                output = gripper.check_grip(obj_id)
                success_output.append(output)
                print(success_output)

                # Cleanup
                gripper.cleanup()
                p.removeBody(env.id)
                env.id = None

            else:
                print("enter valid gripper")
                return

        # convert orientations to euler
        orientations_e_list = [
            p.getEulerFromQuaternion(quat) for quat in orientations
        ]
        orientations_e = np.array(orientations_e_list)

        # split orientations into roll, pitch, yaw
        roll = orientations_e[:, 0]
        pitch = orientations_e[:, 1]
        yaw = orientations_e[:, 2]

        input_data = {
            "pos_x": xi,
            "pos_y": yi,
            "pos_z": zi,
            "orn_roll": roll,
            "orn_pitch": pitch,
            "orn_yaw": yaw,
            "success": success_output,
        }

        data = pd.DataFrame(input_data)
        data.to_csv(filename, index=False)
        print(f"Data generated and saved to {filename}")

        # print output data balance
        print("Success Balance:")
        print(sum(success_output), "successful grasps out of", len(success_output))
        print(
            f"{np.sum(success_output) / len(success_output) * 100:.2f}% success rate"
        )

        print("All data generated successfully")

    elif args.train_classifier:
        
        try:
            data = pd.read_csv(filename)
            print(f"Loaded existing data from {filename} for training.")
        except FileNotFoundError:
            print(
                f"ERROR: Could not find data file {filename}. "
                f"Please run with --generate_points first."
            )
            return

        env = make_environment(gripper_type)
    elif args.test_classifier: 
        # No need to load data here; we will load a trained classifier later.
        env = make_environment(gripper_type)
    else:
        print(
            "use valid terminal commands (e.g., --generate_points, "
            "--train_classifier, or --test_classifier)"
        )
        return

    # classifier and test
    if args.train_classifier and data is not None:
        print(" Training and Testing Classifier")
        classifier = clf.Classifier()
        classifier.train(file=data)
        classifier.validate()
        classifier.retrain_final()
        classifier.test()  # <-- back to the old logic: test in the same call

        # Save the trained classifier so it can be reused for testing on new data
        joblib.dump(classifier, "Classifier/trained_classifier.joblib")
        print("Trained classifier saved to 'Classifier/trained_classifier.joblib'.")

    elif args.test_classifier:
        print(" Testing Classifier on latest CSV data ")

        # Load trained classifier
        try:
            classifier = joblib.load("Classifier/trained_classifier.joblib")
        except FileNotFoundError:
            print(
                "ERROR: Could not find 'trained_classifier.joblib'. "
                "Please run with --train_classifier first."
            )
            return

        # Load latest CSV data for this object + gripper
        try:
            data = pd.read_csv(filename)
            print(f"Loaded data from {filename} for testing on full dataset.")
        except FileNotFoundError:
            print(
                f"ERROR: Could not find data file {filename}. "
                f"Please run with --generate_points first."
            )
            return

        # Test on the entire CSV (new data)
        classifier.test_on_data(data)


    # Keep simulation running
    while env.is_running:
        env.step()


if __name__ == "__main__":
    main()
