import numpy as np

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


class TreeExplain:
    """
    Fit a separate local regression-tree surrogate for each x_point.

    Locality is defined using nearest observations from a real
    reference dataset. No synthetic perturbations are generated.
    """

    def __init__(
        self,
        predict_fn,
        n_neighbors=100,
        max_depth=3,
        min_samples_leaf=5,
        kernel_width=1.0,
        random_state=888,
    ):
        self.predict_fn = predict_fn
        self.n_neighbors = n_neighbors
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.kernel_width = kernel_width
        self.random_state = random_state

    def fit(self, X_reference):
        """
        Save the real reference data and fit the neighbour search.

        X_reference should normally be X_train, not X_test.
        """

        self.X_reference_ = np.asarray(
            X_reference,
            dtype=float,
        )

        self.scaler_ = StandardScaler()
        standardized_x = self.scaler_.fit_transform(
            self.X_reference_
        )

        number_of_neighbors = min(
            self.n_neighbors,
            len(self.X_reference_),
        )

        self.neighbor_model_ = NearestNeighbors(
            n_neighbors=number_of_neighbors,
            metric="euclidean",
        )

        self.neighbor_model_.fit(standardized_x)

        return self

    def explain_instance(
        self,
        x_point,
        explained_class=None,
    ):
        """
        Fit and return a local tree for one observation.
        """

        x_point = np.asarray(
            x_point,
            dtype=float,
        ).ravel()

        standardized_point = self.scaler_.transform(
            x_point.reshape(1, -1)
        )

        distances, indices = (
            self.neighbor_model_.kneighbors(
                standardized_point
            )
        )

        distances = distances.ravel()
        indices = indices.ravel()

        local_x = self.X_reference_[indices]

        # The tree learns neural-network probabilities,
        # not the dataset's true class labels.
        local_probabilities = np.asarray(
            self.predict_fn(local_x),
            dtype=float,
        )

        if local_probabilities.ndim == 1:
            local_probabilities = (
                local_probabilities.reshape(-1, 1)
            )

        original_probabilities = np.asarray(
            self.predict_fn(
                x_point.reshape(1, -1)
            ),
            dtype=float,
        )

        if original_probabilities.ndim == 1:
            original_probabilities = (
                original_probabilities.reshape(1, -1)
            )

        if explained_class is None:
            explained_class = int(
                np.argmax(original_probabilities[0])
            )

        # Give closer real observations greater influence.
        if self.kernel_width is None:
            sample_weights = None
        else:
            sample_weights = np.exp(
                -(distances ** 2)
                / (
                    2
                    * self.kernel_width ** 2
                )
            )

        local_tree = DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
        )

        local_tree.fit(
            local_x,
            local_probabilities,
            sample_weight=sample_weights,
        )

        path_result = self._tree_path_contributions(
            tree=local_tree,
            x_point=x_point,
            explained_class=explained_class,
            num_features=self.X_reference_.shape[1],
        )

        return {
            "tree": local_tree,
            "explained_class": explained_class,
            "baseline": path_result["baseline"],
            "contributions":
                path_result["contributions"],
            "tree_prediction":
                path_result["prediction"],
            "reconstructed_prediction":
                path_result["reconstructed_prediction"],
            "path": path_result["path"],
            "neighbor_indices": indices,
            "neighbor_distances": distances,
            "neighbor_weights": sample_weights,
            "local_x": local_x,
            "local_targets": local_probabilities,
        }
    
    def _tree_path_contributions(
        self,
        tree,
        x_point,
        explained_class,
        num_features,
    ):
        """
        Calculate signed local path contributions for one output class.

        baseline + sum(contributions) = tree prediction
        """

        x_point = np.asarray(
            x_point,
            dtype=float,
        ).ravel()

        contributions = np.zeros(
            num_features,
            dtype=float,
        )

        tree_structure = tree.tree_

        def node_output(node_index):
            values = np.asarray(
                tree_structure.value[node_index],
                dtype=float,
            ).ravel()

            if explained_class >= len(values):
                raise ValueError(
                    f"explained_class={explained_class} "
                    f"is not available at node {node_index}."
                )

            return float(values[explained_class])

        node = 0
        baseline = node_output(node)

        path = []

        while tree_structure.feature[node] >= 0:
            feature_index = int(
                tree_structure.feature[node]
            )

            threshold = float(
                tree_structure.threshold[node]
            )

            if x_point[feature_index] <= threshold:
                child = int(
                    tree_structure.children_left[node]
                )
                direction = "left"
            else:
                child = int(
                    tree_structure.children_right[node]
                )
                direction = "right"

            parent_output = node_output(node)
            child_output = node_output(child)

            contribution = (
                child_output - parent_output
            )

            contributions[feature_index] += contribution

            path.append({
                "parent_node": int(node),
                "child_node": child,
                "feature_index": feature_index,
                "threshold": threshold,
                "feature_value": float(
                    x_point[feature_index]
                ),
                "direction": direction,
                "contribution": contribution,
            })

            node = child

        prediction = node_output(node)
        reconstructed_prediction = (
            baseline + contributions.sum()
        )

        return {
            "baseline": baseline,
            "contributions": contributions,
            "prediction": prediction,
            "reconstructed_prediction":
                reconstructed_prediction,
            "reconstruction_error": float(
                prediction - reconstructed_prediction
            ),
            "path": path,
        }