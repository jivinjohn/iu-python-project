from sqlalchemy import create_engine
import pandas as pd

class DatabaseHandler:
    """
    This class handles all interactions with the SQLite database.
    It can store different types of data (training, ideal functions, matches, test results)
    into separate tables in the database.
    """
    def __init__(self, database_filename):
        """
        Initialize the database connection.

        Args:
            database_filename (str): The name of the SQLite database file.
        """
        # Create a connection to the SQLite database using SQLAlchemy
        self.engine = create_engine(f'sqlite:///{database_filename}')

    def store_training_data(self, training_dataframe):
        """
        Store the training data in the database.

        Args:
            training_dataframe (pd.DataFrame): The training data to store.
        """
        training_dataframe.to_sql(
            "training_data", 
            con=self.engine, 
            if_exists="replace",  # Overwrite the table if it already exists
            index=False           # Don't write row numbers as a separate column
        )

    def store_ideal_functions(self, ideal_functions_dataframe):
        """
        Store the ideal functions data in the database.

        Args:
            ideal_functions_dataframe (pd.DataFrame): The ideal functions data to store.
        """
        ideal_functions_dataframe.to_sql(
            "ideal_functions", 
            con=self.engine, 
            if_exists="replace", 
            index=False
        )

    def store_matched_ideals(self, matched_ideals_dataframe):
        """
        Store the matched training-to-ideal function pairs in the database.

        Args:
            matched_ideals_dataframe (pd.DataFrame): The matched pairs to store.
        """
        matched_ideals_dataframe.to_sql(
            "matched_ideals", 
            con=self.engine, 
            if_exists="replace", 
            index=False
        )

    def store_test_results(self, test_results_dataframe):
        """
        Store the test data mapping results in the database.

        Args:
            test_results_dataframe (pd.DataFrame): The test results to store.
        """
        test_results_dataframe.to_sql(
            "test_mapping", 
            con=self.engine, 
            if_exists="replace", 
            index=False
        )