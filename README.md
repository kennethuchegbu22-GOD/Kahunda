# Kahunda: Machine Learning Pipelines

Welcome to the Kahunda repository. This repository showcases end-to-end predictive analytics and machine learning pipelines utilizing Scikit-Learn to solve real-world industry forecasting challenges.

## 🛠️ Tech stack & Tools
- *Language:* Python
- *ML Libraries:* Scikit-Learn (Linear Regression, Decision Trees, Random Forest), XGBoost, Pandas, NumPy
- *Visualization:* Matplotlib, Seaborn
- *Environment:* Google Colab/ Jupyter Notebooks

## 🚀 Projects Included

## 1. Boston Rideshare Forecasting
- *Objective:* Analyze and predict rideshare pricing dynamics and demand trends for Uber and Lyft services in Boston, MA.
- *Key Focus:* Exploratory Data Analysis (EDA), feature engineering around ride types, distance, and real-time environmental factors, and model optimization.
- *Key Results:* Built and compared linear baselines, decision trees and random forests to minimize validation errors through systematic feature engineering and hyperparameter tuning.

## 2. Walmart Sales Forecasting
- *Objective:* Predict seasonal sales spikes and holiday demand fluctuations across 81 distinct Walmart departments.
- *Key Focus:* Exploratory Data Analysis (EDA), feature engineering around markdown columns, IsHoliday and model optimization.
- *Key Results:* Evaluated multiple regression baselines. The *RandomForestRegressor* was selected as the optimal model, delivering the lowest validation error score by effectively capturing non-linear feature interactions and holiday patterns.

## 3. Rossman Sales Prediction
## Project Title & Overview
*Rossmann Store Sales Prediction*
This project was based on the popular Kaggle competition with the objective of predicting daily sales across 1,115 Rossmann Stores in Germany. Prediction accuracy was evaluated using *Root Mean Square Percentage Error (RMSPE)* across train, validation, and test splits. RMSPE evaluates percentage deviation relative to actual sales rather than absolute dollar values. This ensures fair evaluation by accounting for small stores equally without giving disproportionate weight to high-volume flagship locations.
I evaluated three distinct models: *Linear Regression* , *Decision Trees* , and *Random Forest* . Random Forest emerged as the optimal architecture by effectively mitigating overfitting between training and validation sets. As a practitioner four months into machine learning, I referenced top community submissions and utilized Gemini as an educational guide. My final submission yielded a *Private Leaderboard RMSPE of 0.1337* , placing in the top ~1,900 range.

## Evaluation Metric
$$\text{RMSPE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\frac{y_i - \hat{y}_i}{y_i}\right)^2}$$

## Methodology
## 1. Data Preprocessing
- *Dataset Merging:* Combined store.csv metadata into train.csv ( merged_df ) and test.csv ( merged_test_df ).
- *Imputation Strategy:*
- Imputed missing CompetitionDistance values using the *median* rather than the mean to avoid sensitivity to right-skewed revenue outliers.
- Filled missing Promo2SinceYear and Promo2SinceWeek with 0 (indicating no active Promo2 program).
- Categorized missing PromoInterval entries under a dedicated 'Unknown' category.
- Imputed missing CompetitionOpenSinceMonth with 1 (January) and CompetitionOpenSinceYear with a baseline year of 1990 .
- Filled missing values in the test set Open column with 1 (assuming stores remained open unless specified).
- *Zero-Sales Filtering:* Dropped all records where Sales == 0 (or Open == 0 ). Since closed stores strictly generate zero revenue, excluding them prevents division-by-zero errors in RMSPE calculations and keeps models focused on active commercial operations.
## 2. Feature Engineering & Data Leakage Prevention
- *Temporal Features:* Parsed date values to extract Day , Month , Year , and WeekOfYear .
- *External Weather Integration:* Ingested historic weather metrics (temperature, rainfall, snowfall) for Frankfurt via the OpenMeteo API as a central proxy for regional German weather conditions.
- *Target & Feature Transformation:*
- Applied a log transformation to the target variable ($y \to \log(1+y)$) to stabilize variance across peak sales days and align loss optimization with percentage-based metrics.
- Log-transformed skewed numerical features ( CompetitionDistance ) to improve numerical stability and linear model convergence.
- *Domain Indicators:* Constructed CompetitionStartDate , CompetitionActive , CompetitionMonthsOpen , Log_CompDistance , Public_Holiday , and IsPromo2Active (via custom month mappings).
- *Target Encoding & Leakage Prevention:* Aggregated statistics ( Salesmean , Salesstd , StoreGroup ) were computed *strictly after* splitting the dataset into train_df and val_df . Computing target stats prior to splitting would leak target distribution information into the validation set, artificially deflating validation RMSPE.
- *Feature Pruning:*
- Dropped Customers from model features. Because customer counts are unavailable at inference time in the test set, including this feature during training would induce severe feature leakage.
- Evaluated feature encodings: raw integer IDs for Store work natively with Decision Trees and Random Forests due to ordinal threshold splitting, whereas keeping Store as integer provided a consistent baseline feature set across models without introducing a 1,000+ column sparse matrix through One-Hot Encoding.
## 3. Model Architecture & Hyperparameter Tuning
- *Baseline Setup:* Defined custom evaluation functions ( RETURN_MEAN and RMSPE ) to compute training and validation baselines as comparative benchmarks.
- *Linear Regressor:* Trained on log-transformed sales, converting predictions back to raw values prior to RMSPE calculation. Outperformed the naive baseline.
- *Decision Tree Regressor:* Captured non-linear patterns and complex interactions, but exhibited severe overfitting between train and validation splits.
- *Random Forest Regressor:* Reduced variance and controlled tree-level overfitting compared to single Decision Trees.
- *Hyperparameter Tuning & Reproducibility:*
- Performed hyperparameter tuning to optimize Random Forest generalization.
- Enforced strict experiment reproducibility across all random sampling and model definitions by standardizing random_state=42 and np.random.seed(42) .
- Configured parameter testing sequentially ( n_jobs=1 ) during validation checks, transitioning to full multi-core parallel execution ( n_jobs=-1 ) for fitting the final production model.

## 4. New York City Taxi Fare Prediction

### Project Title & Overview
*New York City Taxi Fare Prediction*
This project is based on the Kaggle New York City Taxi Fare Prediction competition, with the objective of predicting the fare amount (inclusive of tolls) for historical NYC taxi rides (2009–2015) given pickup and dropoff coordinates, timestamps, and passenger counts. Prediction accuracy was evaluated using **Root Mean Squared Error (RMSE)** across training and validation splits, with final test-set predictions submitted to Kaggle.

I evaluated four distinct models: **Linear Regression**, **Decision Tree**, **Random Forest**, and **XGBRegressor**. Tuned `XGBRegressor` emerged as the optimal model, achieving the lowest validation RMSE (`$3.5422`). Referencing top community approaches and using Gemini as an educational guide, my final submission (after two prior iterations) achieved a **Kaggle Private Leaderboard RMSE of `3.08993`**.

### Evaluation Metric
$$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$

**Root Mean Squared Error (RMSE)** measures the typical prediction error in **dollars**—the same units as `fare_amount`—by squaring individual errors, averaging them, and taking the square root. It was chosen because it matches the official competition evaluation metric, keeps error scores directly interpretable in dollar terms (improving validation RMSE from `$9.6105` on the `MeanRegressor` baseline to `$3.5422` with tuned `XGBRegressor`), and penalizes large dollar misses on longer or airport trips more strongly than small errors.

### Methodology

#### 1. Data Preprocessing & EDA
- **Dataset Inspection & Optimized Loading:** Used shell commands (`ls`, `wc -l`, `head`) to inspect the 5.4 GB `train.csv` (~55.4 million rows), `test.csv` (9,914 rows), and `sample_submission.csv` without exhausting RAM. Loaded a reproducible `1.84%` random sample (`1,018,427` rows using `random.seed(42)`) via `pd.read_csv()` with memory-efficient types (`float32` for coordinates/fares, `uint8` for passenger counts), parsed `pickup_datetime`, and omitted the non-predictive `key` column.
- **Invalid Fare & Passenger Filtering:** Inspected `test_df` distributions and dropped 42 rows with negative `fare_amount` as well as rows with `0` or more than `6` passengers (keeping only valid `1–6` passenger trips).
- **Spatial Outlier Filtering:** Defined valid NYC geographic boundaries from `test_df` (`longitude`: `-74.263245` to `-72.986534`; `latitude`: `40.568974` to `41.709557`), flagged out-of-bounds/zero-coordinate rows with a temporary `is_outlier_loc` indicator, and dropped 21,721 anomalous rows.
- **Edge-Case Dropping & Tariff-Based Imputation:**
  - *Scenario 1 (`H_Distance == 0` & `fare_amount == 0`):* Dropped 3 rows containing no distance or fare signal.
  - *Scenario 2 (`H_Distance == 0` & `fare_amount < $2.50`):* Dropped 3 rows below the standard `$2.50` NYC initial meter drop.
  - *Scenario 3 (`H_Distance > 0` & `fare_amount == 0`):* Imputed 16 missing fares using `fare_amount = (H_Distance * 1.56) + 2.50`.
  - *Scenario 4 (`H_Distance == 0` & `fare_amount > $3.00`):* Reversed the tariff formula (`H_Distance = (fare_amount - 2.50) / 1.56`) to recover missing trip distances for 9,777 valid metered trips.
- **Train/Validation Split:** Performed an 80/20 split (`random_state=42`) into `train_df` (794,436 rows) and `val_df` (198,609 rows), extracting 35 numeric/binary predictors (`input_cols`) and `fare_amount` as the target.

#### 2. Feature Engineering
- **Great-Circle Distance & Temporal Features:** Computed `H_Distance` (Haversine distance in km) between pickup and dropoff coordinates, and extracted `Year`, `Month`, `Date`, `Day_of_Week`, and `Hour` from `pickup_datetime`.
- **Airport Bounding Boxes & Landmark Distances:** Created binary indicators (`is_pickup_*`, `is_dropoff_*`) for **JFK**, **EWR**, and **LaGuardia** airport zones to capture flat-rate airport fares and bridge/tunnel tolls, plus continuous Haversine distances (`pickup_dist_*`, `dropoff_dist_*`) from each trip's endpoints to **JFK**, **EWR**, **LGA**, **Times Square**, **The Met Museum**, and **WTC**.
- **Grid Distance & Surcharge Indicators:** Added `abs_diff_longitude`, `abs_diff_latitude`, and approximate city-block `manhattan_dist`, along with binary flags for `is_weekend`, `is_night` (8 PM–6 AM surcharge window), and `is_rush_hour` (weekday 4 PM–8 PM congestion).

#### 3. Model Architecture & Hyperparameter Tuning
- **Evaluation Setup & Hardcoded Benchmark:** Implemented a custom `MeanRegressor` class (`fit` stores `targets.mean()`, `predict` outputs a constant array of that mean) and an `rmse` helper using `root_mean_squared_error`. `MeanRegressor` produced a validation RMSE of `$9.6105` as the minimum benchmark.
- **Baseline Linear Regression:** Trained `LinearRegression` as a baseline, cutting validation RMSE to `$4.5536` (`Train RMSE: 4.4272`) and confirming strong positive weights for airport/toll indicators like `is_dropoff_EWR`.
- **Tree-Based & Ensemble Models (Default):**
  - `DecisionTreeRegressor` memorized training data (`Train RMSE: 0.0000`) and severely overfit (`Val RMSE: 4.9629`).
  - `RandomForestRegressor` substantially reduced overfitting and improved validation RMSE to `$3.5739` (`Train RMSE: 1.2798`).
  - Untuned `XGBRegressor` achieved a much smaller train–validation gap (`Train RMSE: 2.9894` vs. `Val RMSE: 3.6208`), indicating strong regularization potential prior to tuning.
- **Hyperparameter Tuning & Reproducibility:** Built a reusable `tune_model` random-search helper seeded with `random.seed(42)` and `np.random.seed(42)` to tune `DecisionTreeRegressor` (`Val RMSE: 3.8230`), `RandomForestRegressor` (`Val RMSE: 3.5898`), and `XGBRegressor` (`Val RMSE: 3.5422`).
- **Final Training & Submission:** Retrained `XGBRegressor` using `best_xgb_params` on the combined cleaned training and validation sets (`X_full`, `y_full`) and generated `xgb_submission_2.csv` via `predict_and_submit` for Kaggle submission.

## 🛠️ Environment & Setup
To replicate these workflows and run the Jupyter Notebooks locally, ensure you have Python installed and run the following commands:
```bash
# Clone the repository
git clone [https://github.com/kennethuchegbu22-GOD/Kahunda.git](https://github.com/kennethuchegbu22-GOD/Kahunda.git)

# Navigate into the project folder
cd Kahunda

# Install the required data science and ML dependencies
pip install -r requirements.txt
```
