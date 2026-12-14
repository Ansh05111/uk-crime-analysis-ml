UK Police Crime Data Analysis & Classification

Analysis of City of London street-level crime records for August 2026, comparing five classifiers that predict crime type from location.

Key finding: Gradient Boosting reached 33.0% cross-validated accuracy, against 25.0% for a most-frequent-class baseline. Location carries some signal, but not enough to predict crime type reliably.

Dataset
Source: Police.uk Open Data
Records: 793 original, 724 after cleaning
Classes: 11 crime types (categories with fewer than 10 records are grouped into Other crime)
Method
Cleaning: handle blank values, convert coordinates to numbers, drop records missing crime type or coordinates, remove duplicate Crime IDs (records without an ID are kept) and filter to UK bounds.
EDA: crime types, outcomes, map of records and crime type by LSOA area.
Features: longitude, latitude (standardised) and LSOA name (one-hot encoded). Constant columns are dropped.
Models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting and SVM, plus a baseline.
Evaluation: all models use the same 80:20 stratified split and the same 5-fold cross-validation repeated 5 times.

Logistic Regression, Decision Tree, Random Forest and SVM use balanced class weights. Gradient Boosting does not.

Results
Model	CV accuracy	Test accuracy	Test weighted F1	CV balanced accuracy	CV macro F1
Gradient Boosting	33.0%	32.4%	0.309	0.222	0.214
SVM	22.1%	26.2%	0.151	0.098	0.054
Random Forest	21.2%	22.1%	0.228	0.231	0.182
Decision Tree	20.0%	20.0%	0.199	0.212	0.170
Logistic Regression	15.9%	12.4%	0.140	0.109	0.085
Baseline (most frequent)	25.0%	24.8%	0.099	0.091	0.036
Gradient Boosting leads on accuracy and macro F1. Random Forest is slightly higher on balanced accuracy.
Several models score below the baseline on accuracy. Class weighting is a likely reason, as it shifts predictions towards rarer classes.
Macro F1 is low for every model, so performance across crime types is weak.
In Gradient Boosting, longitude (0.52) and latitude (0.39) have the highest feature importance, followed by LSOA name (0.10).
How to run
bash
pip install pandas numpy matplotlib seaborn scikit-learn
python project.py

Download the dataset as 2026-08-city-of-london-street.csv. The script looks in the current folder, Desktop, Downloads and Documents, and asks for the path if it can't find the file.

Outputs
File	Description
cleaned_crime_data.csv	Cleaned dataset
model_comparison.csv / .png	Metrics table and cross-validated score chart
per_class_f1.csv	F1 score per class
eda_*.png	Exploratory charts
confusion_matrix_gradient_boosting.png	Confusion matrix
log_loss_comparison.png	Log loss per model
Limitations
One month and one police force, so results may not generalise.
Imbalanced classes and only location-based features.
Anonymised coordinates are shared by records of different crime types.
Hyperparameters are not tuned.

This is an academic project. It is not for predicting individual behaviour or making policing decisions.

Future work
Tune hyperparameters with nested cross-validation.
Apply sample weights to Gradient Boosting.
Add more months and contextual features.
Author

Ansh Agarwal, B.Tech CSE, Lovely Professional University

Data: Police.uk. Check the source's terms and attribution requirements before redistributing it.
