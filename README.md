# NYC Property Sales : Data Pipeline, Analysis & Modeling

## Purpose

This project uses PySpark to analyze New York City property sales from 2003 to 2019 and to build predictive models from them.
The source data ([Kaggle: johnshuford/new-york-city-property-sales](https://www.kaggle.com/datasets/johnshuford/new-york-city-property-sales)) comes as **85 separate CSV files** (5 boroughs × 17 years). The files don't match each other exactly: column names differ, missing values are recorded in different ways, and the filenames are inconsistent.

The project covers the following steps:

1. **Consolidates** the 85 files into one table.
2. **Cleans** the table and saves it as Parquet.
3. **Explores** the data to find what is associated with sale price.
4. **Models sale price** with regression. Research question: *can a property's sale price be predicted from its size, location and other characteristics?*
5. **Classifies the borough** with multiclass models. Research question: *using only a property's characteristics and its sale, and none of the location columns, can we predict which borough it is in?*

## Repository Structure

```
NYC_Property_Sales/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_data_import_and_consolidation.ipynb     # Download, validate & merge 85 CSVs
│   ├── 02_data_cleaning.ipynb                     # Clean, standardize & type-cast
│   ├── 03_exploratory_data_analysis.ipynb         # EDA of sale price drivers
│   ├── 04_sale_price_modeling.ipynb               # Regression: predict Sale Price
│   └── 05_borough_classification_modeling.ipynb   # Classification: predict Borough
└── data/
    ├── consolidated_nyc_sales.parquet/            # Output of notebook 01 (raw merged data)
    ├── nyc_property_sales_cleaned/                # Output of notebook 02 (final cleaned data)
    └── nyc_property_sales_cleaned.zip             # Zipped copy of the cleaned data
```

## Major Functionality

### 1. Data Import & Consolidation — `notebooks/01_data_import_and_consolidation.ipynb`

- **Download:** Fetches the dataset from Kaggle with `kagglehub`.
- **File collection:** Collects every sales CSV. It skips the `BuildingClassification.csv` lookup file and the duplicate `.ipynb_checkpoints` files.
- **Schema validation:** Compares the column names of all 85 files. Only two columns differ, and only in name, so they are renamed before merging:
  - `Tax Class As Of Final Roll 18/1` → `Tax Class At Present`
  - `Building Class As Of Final Roll 18/1` → `Building Class At Present`
- **Filename parsing:** Reads the `Year` and `Borough_Name` from each filename. It handles 2-digit years such as `03_` → 2003 and turns `StatenIsland` into `Staten Island`.
- **Consolidation:** Combines all files with `unionByName(allowMissingColumns=True)`. The result is **1,626,742 rows × 23 columns**.
- **Output:** `data/consolidated_nyc_sales.parquet`

### 2. Data Cleaning — `notebooks/02_data_cleaning.ipynb`

- **Pre-cleaning profile:** Counts nulls and blank strings in each column, checks `Ease-Ment` and looks at how `Sale Price` is distributed.
- **Cleaning steps:**
  - Drops 26,580 completely empty rows.
  - Trims whitespace in every string column.
  - Replaces blank strings with `NULL`.
  - Drops the empty `Ease-Ment` column.
  - Converts the numeric and date columns from strings to their proper types.
- **Post-cleaning validation:** Checks the row and column counts, the null counts and the schema.
- **Output:** `data/nyc_property_sales_cleaned`

> **Note:** Sales with a $0 or null price are **kept** in the cleaned data. They are transfers that weren't market sales, such as gifts or deed corrections. Each analysis notebook decides whether to filter them out.

### 3. Exploratory Data Analysis — `notebooks/03_exploratory_data_analysis.ipynb`

The EDA looks at five questions:

- **Sale price distribution:** About 30% of sales are $0. Positive prices are heavily right-skewed: the median is about $470K and the mean about $1.22M.
- **Price by borough:** Manhattan has the highest median, at about $735K, and the Bronx the lowest, at about $360K.
- **Trends over time:** Median prices rose in every borough from 2003 to 2019, with a dip around 2008–2011.
- **Size vs. price:** Gross square feet has a moderate positive correlation with sale price (r ≈ 0.47).
- **Building type vs. price:** Median prices differ a lot across the most common building class categories.

**Takeaway:** Borough, year, size and building type are promising predictors for the modeling notebooks.

### 4. Sale Price Modeling (Regression) — `notebooks/04_sale_price_modeling.ipynb`

- **Preprocessing:**
  - Drops duplicate rows.
  - Keeps sales between $10K and $50M, which removes the $0 sales and the extreme outliers.
  - Removes rows with no square footage or a `Year Built` of 1600 or earlier.
  - Shortens the building class columns to their leading code, so they have fewer categories.
- **Models:** Built as Spark ML `Pipeline`s with `StringIndexer`, `OneHotEncoder` and `VectorAssembler`. The two tree models are tuned with 3-fold `CrossValidator`.

| Model | R² | MAE |
|---|---|---|
| Linear Regression (baseline, 4 predictors) | 0.16 | $686,964 |
| **Random Forest (champion)** | **0.65** | **$370,432** |
| Gradient Boosted Trees | 0.63 | $386,338 |

- **Conclusion:** The tree models improve a lot on the baseline. Predictions are still off by more than $370K on average, so sale price depends on more than the available features.

### 5. Borough Classification Modeling — `notebooks/05_borough_classification_modeling.ipynb`

- **Leakage removal:** Excludes the columns that identify the borough directly or almost directly: `Borough`, `Neighborhood`, `Zip Code`, `Address`, `Block`, `Lot` and the "At Present" class columns.
- **Feature engineering:**
  - Log transforms of price and square footage, plus price per square foot.
  - Building age and the sale year and month.
  - Indicator columns that flag when square footage or year built is missing.
  - Unit counts capped at the 99.9th percentile.
  - Building class codes grouped into broader categories.
- **Handling imbalance:** Class weights, computed from the training set only.
- **Models:** Each is a `Pipeline` tuned with k-fold CV on weighted F1:
  - Multinomial Logistic Regression on 4 features (benchmark)
  - Random Forest
  - Gradient Boosted Trees, one-vs-rest
- **Evaluation:** Accuracy, precision, recall, F1, confusion matrices, AUROC (one-vs-rest) and feature importance, followed by a sensitivity analysis of the champion's hyperparameters.

| Model | Test Accuracy | Test Weighted F1 | Macro AUROC |
|---|---|---|---|
| Majority-class baseline (always Queens) | 0.305 | – | – |
| Logistic Regression (benchmark) | 0.436 | 0.406 | 0.764 |
| **Random Forest (champion)** | **0.647** | **0.644** | **0.897** |
| Gradient Boosted Trees | 0.641 | 0.640 | 0.889 |

- **Results:**
  - Manhattan is the easiest borough to identify (F1 0.84) and the Bronx the hardest (F1 0.42).
  - The top features are building age, sale price and land square footage.

## Functions & Key Methods

The project is organized as notebooks and doesn't define any classes. These are the custom functions and the main PySpark methods it uses:

| Function / Method | Notebook | Description |
|---|---|---|
| `year_and_borough(path)` | 01, 03 | Parses a CSV filename and returns `(year, borough)`. Fixes 2-digit years and the spelling of Staten Island. |
| `rename_map` (dict) | 01, 03 | Maps the old column names to the standard names. |
| `make_indexers(cols)` | 05 | Builds a `StringIndexer` for each categorical column (`handleInvalid="keep"`). |
| `make_imputer(cols)` | 05 | Builds a median `Imputer` for the numeric columns. |
| `tune_and_fit(name, pipeline, grid)` | 05 | Runs k-fold CV on a sample, then refits the best parameters on the full training set. |
| `evaluate(name, model, data)` | 05 | Computes accuracy, precision, recall, F1, the confusion matrix and the one-vs-rest AUROC. |
| `plot_confusion(cm, title, ax)` | 05 | Plots a row-normalized confusion matrix. |
| `importances(pipeline_model)` | 05 | Gets the feature importances from a tree model or a OneVsRest model. |
| `tuned_value(param)` | 05 | Gets the champion model's tuned value for a hyperparameter, for the sensitivity analysis. |
| `unionByName(..., allowMissingColumns=True)` | 01 | Combines the per-file DataFrames by matching column names. |
| `F.trim()`, `F.when().otherwise()`, `cast()`, `F.to_date()` | 02 | Trim strings, replace blanks with NULL and set column types. |
| `approxQuantile()`, `stat.corr()`, `percentile_approx` | 03, 05 | Percentiles, correlations and medians. |
| `Pipeline`, `CrossValidator`, `ParamGridBuilder` | 04, 05 | Spark ML pipelines and hyperparameter tuning. |
| `LinearRegression`, `RandomForestRegressor`, `GBTRegressor` | 04 | Regression models. |
| `LogisticRegression`, `RandomForestClassifier`, `GBTClassifier` + `OneVsRest` | 05 | Classification models. |
| `RegressionEvaluator`, `MulticlassClassificationEvaluator`, `BinaryClassificationEvaluator` | 04, 05 | Model evaluation metrics. |

## Setup & Usage

**Prerequisites:** Python 3.10+ and Java (17 or 21), which PySpark needs.

```bash
pip install -r requirements.txt
```

Run the notebooks in order from inside the `notebooks/` folder. Notebooks 03–05 only need the cleaned data in `data/nyc_property_sales_cleaned`, which is already in the repo, so you can run any of them on its own.

> **Path notes:**
> - Notebook 01 sets the local Kaggle cache path by hand. Change it to the path that `kagglehub.dataset_download()` prints on your machine.
> - The first cells of notebook 03 re-read the raw CSVs from the current folder.
> - Notebook 05 reads its data from `~/NYC_Property_Sales/data/nyc_property_sales_cleaned`. Change `DATA_PATH` if your copy of the repo is somewhere else.
