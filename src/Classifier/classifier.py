# import libraries
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix


class Classifier:
    """
    A helper class that trains, tunes, validates, and tests a Random Forest
    classifier for binary success prediction using gripper position and
    orientation features.

    The class expects a tabular dataset containing Cartesian position and
    Euler orientation components for each grasp attempt, together with a
    binary success label. It handles splitting the data into training,
    validation, and test sets, performing hyperparameter search with
    cross-validation, and re-training the best model on the combined
    training and validation data before evaluating on a held-out test set.

    Parameters
    ----------
    None
        The class is initialised without external arguments; all model
        configuration is defined internally.

    Attributes
    ----------
    rf : RandomForestClassifier
        Base Random Forest estimator used inside GridSearchCV.
    param_grid : dict
        Hyperparameter grid defining the search space for tuning the Random
        Forest (e.g. depth, number of trees, feature subset strategy).
    grid_search : GridSearchCV
        Scikit-learn GridSearchCV object configured to perform k-fold
        cross-validation over the defined parameter grid using an F1 score.
    model : RandomForestClassifier or None
        Placeholder attribute for a trained model; the final tuned model is
        stored separately as `final_model` after re-training.
    X, y : np.ndarray
        Full feature matrix and label vector built from the input dataframe.
    X_train_full, X_val, X_test : np.ndarray
        Training, validation, and test feature subsets.
    y_train_full, y_val, y_test : np.ndarray
        Corresponding label subsets for training, validation, and testing.
    X_train_final, y_train_final : np.ndarray
        Combined training + validation data used to fit the final model.
    final_model : RandomForestClassifier
        Random Forest model refit on the combined training and validation
        data using the best hyperparameters found by GridSearchCV.
    """

    def __init__(self):
        self.rf = RandomForestClassifier(
            random_state=42,
            class_weight="balanced",
        )
        # --- Define the hyperparameter grid for tuning ---
        self.param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2"],
        }

        # --- Set up GridSearchCV for hyperparameter tuning ---
        self.grid_search = GridSearchCV(
            estimator=self.rf,
            param_grid=self.param_grid,
            cv=5,  # 5-fold cross-validation
            scoring="f1",  # or 'accuracy', 'roc_auc' depending on your goal
            n_jobs=-1,  # use all available cores
            verbose=0,  # 0 = silent, 2 = detailed
        )

        self.model = None

    def train(self, file="data"):
        """
        Split the dataset into train, validation, and test sets, then run
        hyperparameter tuning with GridSearchCV on the training split.
        """
        xi = file["pos_x"].to_numpy()
        yi = file["pos_y"].to_numpy()
        zi = file["pos_z"].to_numpy()
        roll = file["orn_roll"].to_numpy()
        pitch = file["orn_pitch"].to_numpy()
        yaw = file["orn_yaw"].to_numpy()
        success_output = file["success"].to_numpy()

        orientations_e = np.column_stack((roll, pitch, yaw))

        self.X = np.column_stack((xi, yi, zi, orientations_e))
        self.y = success_output

        (
            self.X_train_full,
            self.X_temp,
            self.y_train_full,
            self.y_temp,
        ) = train_test_split(
            self.X,
            self.y,
            test_size=0.28,      # 28% goes to temp
            random_state=42,
        )
        self.X_val, self.X_test, self.y_val, self.y_test = train_test_split(
            self.X_temp,
            self.y_temp,
            test_size=0.72,   # proportion of temp used as test set
            random_state=42,
        )

        print("Data shapes:")
        print("Train:", self.X_train_full.shape)
        print("Validation:", self.X_val.shape)
        print("Test:", self.X_test.shape)

        self.grid_search.fit(self.X_train_full, self.y_train_full)

        # Print best parameters and best CV score ---
        print("\nBest parameters found:")
        print(self.grid_search.best_params_)
        print(
            f"Best cross-validation score: ({self.grid_search.best_score_:.4f}"
        )

    def validate(self):
        """
        Evaluate the best model from GridSearchCV on the validation set and
        print classification metrics and accuracy.
        """
        best_model = self.grid_search.best_estimator_
        y_val_pred = best_model.predict(self.X_val)

        print("\nValidation performance:")
        print(classification_report(self.y_val, y_val_pred))
        print("Validation accuracy:", accuracy_score(self.y_val, y_val_pred))

        return y_val_pred

    def retrain_final(self):
        """
        Retrain the best-found Random Forest model on the combined training
        and validation sets to obtain the final classifier.
        """
        self.X_train_final = np.vstack((self.X_train_full, self.X_val))
        self.y_train_final = np.concatenate((self.y_train_full, self.y_val))

        self.final_model = RandomForestClassifier(
            **self.grid_search.best_params_,
            random_state=42,
            class_weight="balanced",
        )
        self.final_model.fit(self.X_train_final, self.y_train_final)

    def test(self):
        """
        Evaluate the final model on the held-out test set and print a
        classification report and accuracy score.
        """
        self.y_test_pred = self.final_model.predict(self.X_test)
        # Print confusion matrix
        cm = confusion_matrix(self.y_test, self.y_test_pred)
        print("\nConfusion Matrix:")
        print(cm)

        # Evaluate on the test set
        print("\nFinal Test performance:")
        print(classification_report(self.y_test, self.y_test_pred))
        print("Test accuracy:", accuracy_score(self.y_test, self.y_test_pred))

        return self.y_test_pred
    
    def test_on_data(self, file):
        """
        Evaluate the trained final_model on an arbitrary dataset provided
        as a pandas DataFrame (same columns as the training data).

        Parameters
        ----------
        file : pandas.DataFrame
            DataFrame containing columns:
            - 'pos_x', 'pos_y', 'pos_z'
            - 'orn_roll', 'orn_pitch', 'orn_yaw'
            - 'success' (binary label)

        Returns
        -------
        y_pred : np.ndarray
            Predicted labels for the provided data.
        """
        # Rebuild feature matrix X_new and labels y_true
        xi = file["pos_x"].to_numpy()
        yi = file["pos_y"].to_numpy()
        zi = file["pos_z"].to_numpy()

        roll = file["orn_roll"].to_numpy()
        pitch = file["orn_pitch"].to_numpy()
        yaw = file["orn_yaw"].to_numpy()

        success_output = file["success"].to_numpy()

        orientations_e = np.column_stack((roll, pitch, yaw))
        X_new = np.column_stack((xi, yi, zi, orientations_e))
        y_true = success_output
        

        # Ensure the final model exists
        if not hasattr(self, "final_model") or self.final_model is None:
            raise ValueError(
                "final_model is not trained. "
                "Call retrain_final() before using test_on_data()."
            )

        # Predict on the new data
        y_pred = self.final_model.predict(X_new)

        # Print metrics
        cm = confusion_matrix(y_true, y_pred)
        print("\nConfusion Matrix (provided data):")
        print(cm)

        print("\nPerformance on provided data:")
        print(classification_report(y_true, y_pred))
        print("Accuracy:", accuracy_score(y_true, y_pred))

        return y_pred
