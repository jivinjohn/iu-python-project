import pandas as pd
from src.matcher import IdealFunctionMatcher

def test_matching():
    """
    Test the IdealFunctionMatcher to ensure it correctly matches training functions
    to their corresponding ideal functions.
    """
    # Create a small sample training DataFrame
    train = pd.DataFrame({
        'x': [1, 2, 3],      # x values
        'y1': [2, 4, 6],     # First training function
        'y2': [1, 2, 3]      # Second training function
    })

    # Create a small sample ideal functions DataFrame
    ideal = pd.DataFrame({
        'x': [1, 2, 3],         # x values (must match training x)
        'ideal1': [2, 4, 6],    # First ideal function (matches y1)
        'ideal2': [1, 2, 3]     # Second ideal function (matches y2)
    })

    # Initialize the matcher with the training and ideal data
    matcher = IdealFunctionMatcher(train, ideal)

    # Find the best matches between training and ideal functions
    matched, _ = matcher.find_best_matches()

    # Check that y1 is correctly matched to ideal1
    assert matched['y1'] == 'ideal1', "y1 should match ideal1"

    # Optionally, check that y2 is correctly matched to ideal2
    assert matched['y2'] == 'ideal2', "y2 should match ideal2"

    print("All tests passed!")

# Run the test if this script is executed directly
if __name__ == "__main__":
    test_matching()