# Task 02: Train and Compare Models (Cars MPG Dataset)

Building on my Task 01 baseline (`cars-baseline-project`), this project compares **three different machine learning algorithms** to predict car fuel efficiency (`mpg`) on the **exact same 80/20 train/test split**.

## What I Did
- Loaded the public `mpg` dataset using `seaborn` and removed rows with missing values.
- Used the exact same features (`cylinders`, `displacement`, `horsepower`, `weight`, `acceleration`, `model_year`) and the exact same 80/20 train/test split (`random_state=42`) as Task 01.
- Kept the Task 01 baseline (`DummyRegressor` mean strategy: **5.88 mpg MAE**) and `LinearRegression` (**2.50 mpg MAE**) for reference.
- Trained two additional algorithms: **Random Forest Regressor** and **Gradient Boosting Regressor**.

## Model Comparison Results
| Model | MAE (mpg) | RMSE (mpg) | R² |
0	Random Forest	| 1.72 | 2.42	| 0.8850 | 
1	Gradient Boosting	| 1.82 | 2.52 |	0.8752 |
2	Linear Regression	| 2.50 |	3.24 | 0.7942 |
3	Dummy Baseline (Mean)	| 5.88 |	7.18 | -0.0114 |


*(Lower MAE and RMSE are better; higher R² is better.)*

## Key Decisions
- **Metric choice:** Used **MAE (Mean Absolute Error)** as the primary metric because it matches Task 01 and shows the average error directly in `mpg`, alongside **RMSE** and **R²**.
- **Fair comparison:** Every model was trained and tested on the exact same `train_test_split(test_size=0.2, random_state=42)`.
- **Winner:** `[Random Forest]` achieved the best results on the test set.

## How to Run
1. Install the required libraries:
   ```bash
   pip install numpy pandas seaborn scikit-learn
