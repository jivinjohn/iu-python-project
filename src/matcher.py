import numpy as np
import pandas as pd

class IdealFunctionMatcher:
    """
    This class is responsible for matching training functions to ideal functions,
    and for mapping test data to the best-matched ideal functions.
    """

    def __init__(self, train_df, ideal_df):
        """
        Initialize the matcher with training and ideal function data.

        Args:
            train_df (pd.DataFrame): DataFrame containing the training data.
            ideal_df (pd.DataFrame): DataFrame containing the ideal functions.
        """
        self.train_df = train_df
        self.ideal_df = ideal_df

    def find_best_matches(self):
        """
        For each training function, find the ideal function that is the closest match.
        The match is based on the sum of squared differences (least squares error).

        Returns:
            tuple: 
                - matches (dict): Maps each training function to its best-matched ideal function.
                - max_devs (dict): Maps each training function to the maximum deviation from its match.
        """
        matches = {}   # To store the best ideal function for each training function
        max_devs = {}  # To store the maximum deviation for each match

        x = self.train_df['x']  # The x values (shared by all functions)

        # Loop through each training function (skip the 'x' column)
        for train_col in self.train_df.columns[1:]:
            min_error = float('inf')
            best_match = None

            # Compare with each ideal function (skip the 'x' column)
            for ideal_col in self.ideal_df.columns[1:]:
                # Calculate the sum of squared differences (error)
                error = np.sum((self.train_df[train_col] - self.ideal_df[ideal_col]) ** 2)
                if error < min_error:
                    min_error = error
                    best_match = ideal_col

            # Store the best match and its maximum deviation
            matches[train_col] = best_match
            max_devs[train_col] = np.max(np.abs(self.train_df[train_col] - self.ideal_df[best_match]))

        return matches, max_devs

    def map_test_data(self, test_df, matches, max_devs):
        """
        Map each test data point to the best-matched ideal function, if it fits within the allowed deviation.

        Args:
            test_df (pd.DataFrame): The test data to map.
            matches (dict): The best-matched ideal function for each training function.
            max_devs (dict): The maximum allowed deviation for each match.

        Returns:
            pd.DataFrame: DataFrame containing the mapping results.
        """
        results = []

        # Go through each test data point
        for _, row in test_df.iterrows():
            x, y = row['x'], row['y']

            # Try to map this point to one of the matched ideal functions
            for train_col, ideal_col in matches.items():
                # Find the ideal function's y value at this x
                ideal_y = self.ideal_df[self.ideal_df['x'] == x][ideal_col].values
                if len(ideal_y) == 0:
                    continue  # No matching x value in ideal function

                delta = np.abs(y - ideal_y[0])  # Difference between test y and ideal y

                # Only accept if the difference is within the allowed deviation (with a safety margin)
                if delta <= max_devs[train_col] * np.sqrt(2):
                    results.append({
                        'x': x,
                        'y': y,
                        'delta_y': delta,
                        'ideal_func': ideal_col
                    })
                    break  # Stop after the first match

        return pd.DataFrame(results)