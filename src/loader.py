import pandas as pd

class DataLoader:
    """
    Here class is responsible for loading data from csv files
    The three types of datas are training data, ideal functions, and test data.
    """

    "def __init__(self, train_path, ideal_path, test_path):"
    def __init__(self, train_path: str, ideal_path: str, test_path: str):
    
        """
        Initialize the DataLoader with file paths for each dataset.

        Args:
            train_path (str): Path to the training data CSV file.
            ideal_path (str): Path to the ideal functions CSV file.
            test_path (str): Path to the test data CSV file.
        """
        self.train_path = train_path
        self.ideal_path = ideal_path
        self.test_path = test_path

    def load_all(self):
        """
        it loads all datasets and returns data as tuples 

        these tuples contains dataframs
                - training data
                - ideal functions data
                - test data
        """
        # Read the training data from CSV
        train_df = pd.read_csv(self.train_path)
        # Read the ideal functions data from CSV
        ideal_df = pd.read_csv(self.ideal_path)
        # Read the test data from CSV
        test_df = pd.read_csv(self.test_path)
        # Return all three DataFrames as a tuple
        return train_df, ideal_df, test_df
