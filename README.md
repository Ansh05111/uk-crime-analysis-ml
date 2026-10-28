# UK Police Crime Data Analysis & Classification

A Python-based data analysis and machine learning project that explores City of London street-level crime records for **August 2026** and compares five supervised classification algorithms for predicting crime type using location-related features.

## Project Overview

The project analyzes crime records, explores geographical patterns, preprocesses the dataset, and evaluates multiple machine learning classifiers. It also examines the limitations of predicting crime categories using location data alone.

## Objectives

- Clean and preprocess the crime dataset.
- Perform exploratory data analysis (EDA).
- Visualize crime-type distributions and geographical patterns.
- Train and evaluate five classification models.
- Compare model performance using standard evaluation metrics.
- Understand the effects of class imbalance and limited input features.

## Dataset

- **Source:** [Police.uk Open Data](https://data.police.uk/data/)
- **Dataset:** City of London street-level crime records
- **Reporting period:** August 2026
- **Original records:** 793
- **Records after cleaning:** 724
- **Crime classes after preprocessing:** 11

The dataset contains crime categories, geographical coordinates, LSOA area information, and recorded outcome information.

## Data Preprocessing

The preprocessing pipeline includes:

- Standardizing column names and handling blank values.
- Converting longitude and latitude to numeric values.
- Removing records with missing crime type or coordinates.
- Checking duplicate Crime IDs while retaining records without an ID.
- Filtering coordinates using broad UK geographic bounds.
- Grouping rare crime categories into `Other crime`.
- Scaling numerical features and one-hot encoding categorical features.

The cleaned dataset is saved as `cleaned_crime_data.csv`.

## Exploratory Data Analysis

The project generates visualizations to explore:

- **Crime Type Distribution:** Counts of records across crime categories.
- **Crime Outcomes:** The most frequent recorded outcome categories.
- **Geographic Distribution:** Crime-record coordinates around central London.
- **Crime Type by LSOA Area:** Distribution of crime categories across frequently occurring areas.

## Machine Learning Models

Five supervised classification algorithms are implemented:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. Support Vector Machine (SVM)

The models use longitude, latitude, and LSOA area name as candidate input features. Numerical features are standardized, and categorical features are one-hot encoded through a scikit-learn pipeline.

Each model uses an 80:20 stratified train-test split. Different random seeds are used for the individual model splits.

## Model Evaluation

The classifiers are evaluated using:

- **Accuracy**
- **Weighted Precision**
- **Weighted Recall**
- **Weighted F1 Score**
- **Macro F1 Score**
- **Log Loss**

Additional outputs include a classification report, a Gradient Boosting confusion matrix, and feature-importance estimates.

### Current Results

In the current reported experiment, Gradient Boosting achieved approximately **30.3% accuracy** and a **0.285 weighted F1 score**. Its accuracy was modestly higher than the approximately 25% majority-class baseline.

These results indicate that location-related features alone have limited ability to distinguish crime categories in this dataset. Performance may vary across classes, particularly for categories with fewer examples.

**Important:** Each classifier uses a different train-test split, so the results are not a strict head-to-head comparison on identical test records.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Outputs

The script generates the following files:

| File | Description |
|---|---|
| `cleaned_crime_data.csv` | Preprocessed crime dataset |
| `model_comparison.csv` | Evaluation metrics for the five classifiers |
| `model_comparison.png` | Comparison of Accuracy, Precision, Recall, and F1 Score |
| `eda_crime_types.png` | Crime-type distribution |
| `eda_outcomes.png` | Crime outcome distribution, when the required column is available |
| `eda_map.png` | Geographic distribution of crime records |
| `eda_lsoa_by_type.png` | Crime types across the eight most frequent LSOA areas, when available |
| `confusion_matrix_gradient_boosting.png` | Gradient Boosting confusion matrix |
| `log_loss_comparison.png` | Log-loss comparison across classifiers |
| `per_class_f1.csv` | Per-class F1 scores for each classifier |

## Installation

Ensure Python 3.9 or later is installed.

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to Run

1. Clone or download this repository.
2. Place the dataset file `2026-08-city-of-london-street.csv` in the same folder as `project.py`.
3. Install the required Python libraries.
4. Run the script:

```bash
python project.py
```

The cleaned dataset, model evaluation results, and plots will be generated in the working directory.

## Limitations

- The dataset covers only one month and one police-force area.
- Crime categories are imbalanced.
- Anonymized coordinates can be shared by records from different crime categories.
- Only a small set of location-related features is used.
- The test set is relatively small.
- Different train-test splits make direct model comparisons less conclusive.

The results are intended for academic analysis and model comparison, **not for predicting individual criminal behaviour or making policing decisions**.

## Future Improvements

- Evaluate all classifiers on the same train-test split.
- Use repeated stratified cross-validation.
- Tune model hyperparameters.
- Explore methods for handling class imbalance.
- Incorporate additional temporal or contextual features where reliable data are available.
- Evaluate performance separately for each crime category.

## Author

**Ansh Agarwal**  
B.Tech Computer Science and Engineering  
Lovely Professional University

## License and Data

Crime records are sourced from [Police.uk Open Data](https://data.police.uk/data/). Refer to the source's applicable data terms and attribution requirements before redistributing the dataset.

---

*This project was developed for academic learning and experimentation in data analysis and machine learning.*
