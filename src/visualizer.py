import numpy as np

from bokeh.plotting import figure, show, output_file
from bokeh.layouts import column

class BaseHandler:
    """A simple base class to demonstrate inheritance."""
    
    def log(self, message):
        print(f"[LOG]: {message}")

class Visualizer(BaseHandler):

    """
    This class is responsible for visualizing the training data, ideal functions,
    and mapped test results using interactive Bokeh plots.
    """

    def __init__(self, train_df, ideal_df, test_df, matched, mapped_results):
        """
        Initialize the Visualizer with all necessary data.

        Args:
            train_df (pd.DataFrame): The training data.
            ideal_df (pd.DataFrame): The ideal functions data.
            test_df (pd.DataFrame): The test data.
            matched (dict): Mapping of training function names to their best-matched ideal function names.
            mapped_results (pd.DataFrame): The test data points mapped to ideal functions.
        """
        self.train_df = train_df
        self.ideal_df = ideal_df
        self.test_df = test_df
        self.matched = matched
        self.mapped_results = mapped_results

    def plot_all(self):
        """
        Create and display interactive plots for:
        - Each training function and its matched ideal function
        - The mapped test data points

        All plots are saved to an HTML file and opened in the browser.
        """
        self.log("Starting visualization process...") 
        plots = []

        # Plot each training function against its matched ideal function
        for train_col, ideal_col in self.matched.items():
            p = figure(
                title=f"Training {train_col} vs Ideal {ideal_col}",
                width=800,
                height=300
            )
            # Plot the training function (blue line)
            p.line(
                self.train_df['x'],
                self.train_df[train_col],
                color="blue",
                legend_label=f"Training: {train_col}"
            )
            # Plot the matched ideal function (green line)
            p.line(
                self.ideal_df['x'],
                self.ideal_df[ideal_col],
                color="green",
                legend_label=f"Ideal: {ideal_col}"
            )
            plots.append(p)

        # Optionally, plot the mapped test data points
        if not self.mapped_results.empty:
            p_test = figure(
                title="Test Data Mapped to Ideal Functions",
                width=800,
                height=300
            )
            # Plot test data points as red circles
            p_test.circle(
                self.mapped_results['x'],
                self.mapped_results['y'],
                size=5,
                color="red",
                legend_label="Mapped Test Points"
            )
            plots.append(p_test)
            # Create a histogram for delta_y values
    
        if 'delta_y' in self.mapped_results.columns:
            hist, edges = np.histogram(self.mapped_results['delta_y'], bins=20)
           
            bin_centers = (edges[1:]) / 2
            bin_width = edges[1] - edges[0]

            p_hist = figure(
            title="Histogram of Δy (Mapping Errors)",
            width=800,
            height=300
    )
            p_hist.vbar(
            x=edges[:-1],            # left edge of each bin
            top=hist,                # bar heights
            width=np.diff(edges),    # bar widths
            fill_color="navy",
            line_color="black"
     )

            plots.append(p_hist)


        # Save all plots to an HTML file and open in the browser
        output_file("plots.html")
        show(column(*plots))