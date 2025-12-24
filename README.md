# Robotic Grasp Simulation & Classification

This project simulates robotic grasps in PyBullet using two different grippers
(two-finger PR2 gripper and a three-finger SDH-style gripper), generates labelled
datasets of successful/failed grasps, and trains a Random Forest classifier to
predict grasp success from spawn position and orientation used as features.

The pipeline is:

1. **Generate grasp data in simulation**  
   Random approach poses are sampled on a sphere around the object, executed in
   PyBullet, and labelled as success (1) or failure (0) depending on grasp result.
2. **Train and tune a classifier**  
   A Random Forest is tuned with cross-validation and trained on the generated
   dataset, for hyperparameter tuning.
3. **Evaluate / test the classifier**  
   The tuned model is retrained on train+validation data and evaluated on a
   held-out test set.

All entry points are in `main.py`, which is controlled from the command line
using `argparse` flags. 


## Project Structure

Main file structure:

- `main.py`
- `Classifier/`
   - `classifier.py`
   - `trained_classifier.joblib`
- `grippers/`
  - `sdh/`
    - `sdh.urdf`
- `grippers.py`
- `simulation_environment.py`
- `objects.py`
- `point_generator.py`
- `generated_data/`  
  *(files will be saved here after data for each gripper–object pair is generated)*
  - `cube_2fingered_grasp_data.csv`
  - `cube_3fingered_grasp_data.csv`
  - `sphere_2fingered_grasp_data.csv`
  - `sphere_3fingered_grasp_data.csv`
- `requirements.txt`
 

## Installation

Clone the repo and install dependencies:

```bash
git clone https://github.com/yourusername/project-name.git
cd project-name
pip install -r requirements.txt
```

## Usage

### Running Code
specifying parameters:
- `object_name`
   - specify either 'cube' or 'sphere' for grasping
- `num_samples`
   - specify number of points (grasping positions and orientations) to be generated (recommended -200 samples)
- `gripper_type`
   - specify either '2' for 2-fingered gripper or '3' for 3-fingered gripper

specifying mode (in reccommended order):
- `generate_points`
   - Generates speicified number of points and saves to csv file named accordingly
   - Example usage:
 ```bash
$ python main.py --object_name cube --num_samples 200 --gripper_type 2 --generate_points
```
- `train_classifier`
   - Uses latest generated points from csv file (based on specified gripper and object type) to train classifier
   - Run this after required points have been generated or at the same time with 'generate_points' called first
   - Note: also includes validating and testing on part of the generated data
     
```bash
$ python main.py --object_name cube --num_samples 200 --gripper_type 2 --generate_points --train_classifier
```
or 
```bash
$ python main.py --object_name cube --num_samples 200 --gripper_type 2 --train_classifier
```
- `test_classifier`
   - Tests pre_trained classifier ('train_classifier' should be run first so that the classifier is trained and saved), on any generated data points (uses most recently generated data in csv file).
```bash
$ python main.py --object_name cube --num_samples 20 --gripper_type 2 --generate_points --test_classifier
```
       
## Dependencies 

- Python 3.10+
- Pybullet 3.2.7
- Scipy 1.16.3
- Scikit-learn 1.7.2
- Numpy 2.1.1
- Pandas 2.3.3
- Joblib 1.4.2





