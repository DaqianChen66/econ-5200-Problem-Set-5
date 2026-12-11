# econ-5200-Problem-Set-5
# Churn prediction and discount targeting

This ECON 5200 project uses 8,000 simulated customers to compare churn-risk targeting with targeting by estimated discount response. [The executed notebook](Econ_5200_PS5.ipynb) covers preprocessing leakage, nested cross-validation, calibration, policy value, and a proposed randomized trial.

On 1,600 held-out customers, the selected logistic model reached average precision of 0.529 and top-decile lift of 1.46. At 10% targeting, the risk policy had an expected net value of −$1,206 under the simulated truth. The T- and S-learners improved ranking relative to the risk policy, while their individual effect estimates remained noisy.

To reproduce the analysis, keep the notebook beside the src folder. Start Jupyter in this directory, then restart the kernel and run all cells. In Colab, place churn_pipeline.py under src/ in the runtime working directory before running the notebook. The verified environment used Python 3.12.16, NumPy 2.5.5, pandas 3.0.1, SciPy 1.18.1, scikit-learn 1.10.0, and Matplotlib 3.11.2. The notebook generates its own data and imports the [pipeline source](src/churn_pipeline.py). The [appendix](ai-appendix.md) records the assistance used.
