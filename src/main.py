# Import necessary modules and classes
from loader import DataLoader           # Handles loading CSV data
from database import DatabaseHandler    # Handles database operations
from matcher import IdealFunctionMatcher # Handles matching logic
from visualizer import Visualizer       # Handles plotting/visualization
import pandas as pd                     # works with data tables

def main():
    # Step 1: Load the datas from CSV files
    # We have three files: training data, ideal functions, and test data
    data_loader = DataLoader(
        "data/train.csv", 
        "data/ideal.csv", 
        "data/test.csv"
    )
    training_data, ideal_functions, test_data = data_loader.load_all()

    # Step 2: Store the loaded data in one database for easy access
    database = DatabaseHandler("ideal_function.db")
    database.store_training_data(training_data)
    database.store_ideal_functions(ideal_functions)

    # Step 3: Then find the best matching ideal functions for each training function
    matcher = IdealFunctionMatcher(training_data, ideal_functions)
    # matched_ideals: dictionary mapping training function to ideal function
    # deviations: dictionary mapping training function to deviation value
    matched_ideals, deviations = matcher.find_best_matches()
    
    # convert the matches to a dataframe so its easy to store and view
    matches_df = pd.DataFrame(
        list(matched_ideals.items()), 
        columns=["Training_Function", "Ideal_Function"]
    )
    database.store_matched_ideals(matches_df)

    # Step 4: Map the test data to the best-matched ideal functions
    # This will help us see how well the ideal functions predict new data
    mapped_test_results = matcher.map_test_data(test_data, matched_ideals, deviations)
    database.store_test_results(mapped_test_results)

    # Step 5: Visualize everything for better understanding
    # This will create plots which shows the training data, ideal functions, and test results
    visualizer = Visualizer(
        training_data, 
        ideal_functions, 
        test_data, 
        matched_ideals, 
        mapped_test_results
    )
    visualizer.plot_all()

# This ensures the main function runs only if this script is executed directly
if __name__ == "__main__":
    main()
