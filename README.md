# Titanic Survival Analysis

Exploratory data analysis, visualization and classification of passenger survival on the Titanic (891 records), comparing a Decision Tree, a Random Forest and AdaBoost.

Group project for **ISE 291 - Introduction to Data Science** (Term T261, Section 04, Team 11).

![Python](https://img.shields.io/badge/Python-3.x-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-models-orange) ![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626)

## Table of Contents

- [Project Overview](#project-overview)
- [Research Question](#research-question)
- [Project Objectives](#project-objectives)
- [Dataset Description](#dataset-description)
- [Tools and Technologies](#tools-and-technologies)
- [Data Cleaning and Preprocessing](#data-cleaning-and-preprocessing)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Data Visualization](#data-visualization)
- [Feature Engineering](#feature-engineering)
- [Machine Learning Models](#machine-learning-models)
- [Model Evaluation and Comparison](#model-evaluation-and-comparison)
- [Key Findings](#key-findings)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [My Contribution](#my-contribution)
- [Team Credits](#team-credits)
- [How to Run the Project](#how-to-run-the-project)
- [Dataset Source](#dataset-source)

## Project Overview

This project studies which passenger characteristics are associated with recorded survival on the Titanic and how well three interpretable classifiers can predict that outcome. The workflow covers data quality checks, outlier filtering, feature construction, exploratory analysis, model building with leakage-aware preprocessing, and a comparison of models using cross-validation and an untouched holdout set.

The analysis is **descriptive and educational**. It reports historical associations, not causes, and it is not intended for operational safety decisions.

The full analysis is in [`notebooks/Titanic_Survival_Analysis.ipynb`](notebooks/Titanic_Survival_Analysis.ipynb).

## Research Question

Can passenger characteristics (class, sex, age, family and ticket information, fare, port of embarkation) describe and predict recorded survival in the Titanic passenger data?

## Project Objectives

- Describe the 891 labeled passenger records and assess data quality.
- Prepare mixed numerical and categorical data without leaking information from the evaluation data into preprocessing.
- Explore how survival varies by sex, passenger class, port, age, fare and family composition.
- Compare three classifiers (Decision Tree, Random Forest, AdaBoost) with a reproducible selection rule.
- State clearly what the results can and cannot support.

## Dataset Description

| Item | Detail |
|---|---|
| Source | Kaggle, *Titanic - Machine Learning from Disaster* (`train.csv`) |
| Unit of analysis | One passenger |
| Records | 891 passengers |
| Columns | 12 (PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked) |
| Target | `Survived` (0 = no, 1 = yes): 549 did not survive, 342 survived |
| Missing values | Age 177 (19.87%), Cabin 687 (77.10%), Embarked 2 (0.22%) |
| Data quality checks | 0 duplicate rows, 0 duplicate IDs, 0 negative ages or fares, 0 invalid class or target codes |

The raw file is **not** included in this repository; see [Dataset Source](#dataset-source) and [`data/README.md`](data/README.md).

## Tools and Technologies

- **Language:** Python
- **Data handling:** pandas, NumPy
- **Visualization:** Matplotlib, seaborn
- **Modeling and evaluation:** scikit-learn (DecisionTreeClassifier, RandomForestClassifier, AdaBoostClassifier, StratifiedKFold, train_test_split)
- **Environment:** Jupyter notebook (IPython)

See [`requirements.txt`](requirements.txt).

## Data Cleaning and Preprocessing

- **Quality review:** types, missingness, duplicates, invalid codes and zero or fractional values were checked. Zero fares (15), infant ages (7) and multiple cabin labels (24) were kept as plausible records rather than treated as errors.
- **Outlier filtering:** 1.5 x IQR fences on `Age` (11 records removed) and `Fare` (115 removed) leave **765** of 891 passengers. This is a deliberate exercise with a real side effect: it removes 109 of the 216 first-class passengers, so first-class share drops from 24.2% to 14.0% and overall survival from 38.4% to 34.2%. A within-class IQR comparison is included as a sensitivity diagnostic.
- **Leakage control:** the mean age, the most frequent port and the ticket-group frequencies are computed on the training partition only and then applied to validation or holdout rows. Unseen tickets receive a group size of one.
- **Encoding:** nominal inputs (class, sex, port, title) are one-hot encoded; scaling is not needed for tree-based models.
- **Original data untouched:** the CSV is read-only; all cleaning happens on a copy.

## Exploratory Data Analysis

Every figure in the notebook is followed by a purpose, observation, interpretation and business implication. Main observations from the raw 891 records:

- **Target balance:** 549 non-survivors vs 342 survivors (moderate imbalance), which motivates stratified splits and balanced accuracy.
- **Sex:** survival 74.2% for women vs 18.9% for men.
- **Class:** survival 63.0% (first), 47.3% (second), 24.2% (third).
- **Port:** survival 55.4% (Cherbourg), 39.0% (Queenstown), 33.7% (Southampton); this likely reflects passenger composition rather than the port itself.
- **Sex and class together:** survival ranges from **96.8%** for first-class women to **13.5%** for third-class men.
- **Fare:** heavily right-skewed (median 14.45, mean 32.20, maximum 512.33); median fare is 10.50 for non-survivors and 26.00 for survivors.
- **Age:** 714 recorded ages (median 28); the survivor and non-survivor age distributions overlap heavily.

![Survival counts](docs/img/eda_survival_counts.svg)

![Survival rates by group](docs/img/eda_survival_rates.svg)

![Survival rate by sex and class](docs/img/eda_survival_sex_class_heatmap.svg)

## Data Visualization

The notebook builds distribution plots for every raw variable, grouped survival-rate charts, a sex-by-class heatmap, an age-by-outcome histogram, an age-fare scatter plot, a correlation heatmap, a pairplot and a fare-by-class-and-outcome boxplot, followed by model comparison, confusion matrix, decision-tree and feature-importance figures. Run the notebook to render them with Matplotlib and seaborn.

The charts shown in this README are lightweight SVG re-renderings of the numbers the notebook computes (same data, same pipeline); their styling differs from the notebook's own Matplotlib output.

![Age distributions by survival outcome](docs/img/eda_age_distribution.svg)

![Correlation heatmap](docs/img/eda_correlation_heatmap.svg)

Passenger class and fare have a negative Pearson correlation of about -0.55; several variables carry overlapping information.

## Feature Engineering

Built from the ten original candidate inputs:

| Feature | Construction |
|---|---|
| `Title` | Extracted from `Name`; Mlle/Ms mapped to Miss and Mme to Mrs; Mr, Mrs, Miss, Master kept, all others grouped as Other |
| `FamilySize` | `SibSp + Parch + 1` |
| `IsAlone` | 1 if `FamilySize` is 1 |
| `HasCabin` | 1 if a cabin value is recorded (missingness is kept as a signal, not guessed) |
| `TicketGroupSize` | Number of passengers sharing the same ticket code in the training partition |
| One-hot indicators | `Pclass`, `Sex`, `Embarked`, `Title` |

After encoding, the development table has 21 model inputs.

## Machine Learning Models

All three models use entropy-based trees on identical partitions: a stratified 80/20 development/holdout split (612 / 153 passengers), with a further stratified split of the development set (459 fit / 153 validation) and five-fold stratified cross-validation on the development set.

| Model | Configuration |
|---|---|
| Decision Tree | `max_depth=4`, `min_samples_leaf=10`, `random_state=42` |
| Random Forest | 200 trees, `max_depth=6`, `min_samples_leaf=3`, `random_state=42` |
| AdaBoost | 6 decision stumps (`max_depth=1`), `learning_rate=0.75`, `random_state=10` |

## Model Evaluation and Comparison

The model is selected by **mean five-fold cross-validation balanced accuracy on the development set**; the holdout is not used for selection.

| Model | CV balanced acc. (SD) | Holdout accuracy | Holdout balanced acc. | Holdout precision | Holdout recall | Holdout specificity |
|---|---|---|---|---|---|---|
| **Decision Tree** | **81.0% (4.0%)** | **82.4%** | **78.7%** | 77.8% | 67.3% | 90.1% |
| Random Forest | 78.9% (3.5%) | 79.7% | 73.9% | 78.4% | 55.8% | 92.1% |
| AdaBoost | 75.7% (4.4%) | 81.0% | 76.8% | 76.7% | 63.5% | 90.1% |

Holdout set: 153 passengers (52 survivors, 101 non-survivors). The selected Decision Tree produced 91 true negatives, 10 false positives, 17 false negatives and 35 true positives.

![Model comparison](docs/img/model_comparison.svg)

![Holdout confusion matrices](docs/img/model_confusion_matrices.svg)

A depth sensitivity check on the development folds (depths 3, 4, 5, 6) gave balanced accuracy of 80.2%, 81.0%, 80.2% and 77.1%, so the chosen depth of 4 was the best of the tested values.

## Key Findings

- **Decision Tree is the selected model:** 82.4% holdout accuracy and 78.7% balanced accuracy, with the highest development cross-validation score (81.0%).
- **Differences between models are modest.** Random Forest leads the single validation split, but its cross-validation mean is only 2.1 percentage points below the tree, less than one fold standard deviation.
- **All models find non-survivors more reliably than survivors** (specificity 90-92% vs recall 56-67%).
- **Sex, class and title carry most of the signal.** The fitted tree relies mainly on `Title_Mr` (importance 0.516), `Fare` (0.178) and `FamilySize` (0.137), about 83% of total importance. `Title_Mr` captures most adult men, so `Sex` itself adds no further split.
- **Strong historical associations:** survival ranged from 13.5% (third-class men) to 96.8% (first-class women). These are associations, not causal estimates.

![Feature importance of the selected tree](docs/img/model_feature_importance.svg)

## Limitations

- The IQR outlier filter was applied **before** splitting and removes about half of first-class passengers, so results apply to the filtered cohort (765 passengers) and may be optimistic.
- The holdout set is small (153 passengers), and the validation split is smaller still; fold standard deviations are around 4 percentage points.
- Age is imputed with a simple training mean, and cabin information is mostly missing.
- Feature importance is specific to the fitted model and correlated inputs; it is not evidence of causation.
- The data is a competition extract, not original archival records.
- Historical associations should not inform modern emergency decisions or discriminatory treatment.

## Future Improvements

- Estimate outlier thresholds inside training folds, compare class-specific fences and evaluate on an unfiltered cohort.
- Check extreme fares against archival records before excluding them.
- Compare mean and median age imputation and improve missing cabin and age information.
- Tune tree depth, leaf size and ensemble size using development cross-validation only.
- Use repeated cross-validation and an independent, representative dataset for evaluation.
- Examine errors by passenger group.

## My Contribution

This was a three-person project. **My main role was Exploratory Data Analysis and Data Visualization** (the allocation recorded on the project cover page). In the notebook this corresponds to the exploratory analysis section, which includes:

- the descriptive summary of all raw variables and numerical summaries by survival outcome;
- single-variable distribution plots for age, fare, sex, class, port, siblings/spouses and parents/children;
- survival-rate comparisons by sex, class and port, and fare by outcome;
- the age-by-outcome histogram, the sex-by-class survival heatmap, the age-fare scatter plot and the correlation heatmap;
- the pairplot and the grouped fare boxplot, together with the written purpose, observation, interpretation and implication for each figure.

Data discovery, quality checks and preparation, and model building, evaluation and conclusions were allocated to my teammates (see below). The project report was also produced with AI assistance, which its reference list discloses.

## Team Credits

**Team 11, ISE 291 Introduction to Data Science, Section 04, Term T261**

| Team member | Contribution allocation (from the project cover page) |
|---|---|
| Basil Alghamdi | Data discovery, quality and preparation |
| Asim Khurmi | Exploratory analysis and visualization |
| Khaled Alqahtani | Model building, evaluation and conclusions |

## How to Run the Project

```bash
# 1. Clone the repository
git clone https://github.com/qpiz/Titanic-Data-Analysis.git
cd Titanic-Data-Analysis

# 2. Create an environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Download train.csv from Kaggle into data/ (see data/README.md)

# 4. Open the notebook from the notebooks/ folder
cd notebooks
jupyter lab Titanic_Survival_Analysis.ipynb
```

The notebook reads the data with the relative path `../data/train.csv`, so it must be launched from `notebooks/`. To execute it headlessly:

```bash
jupyter nbconvert --to notebook --execute Titanic_Survival_Analysis.ipynb --output executed.ipynb
```

Random seeds are fixed, so results should reproduce. Minor display differences can occur across pandas versions. If any plot cell shows an "omitted" placeholder, re-run it to render the figure.

### Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md            # how to obtain train.csv (file not committed)
├── notebooks/
│   └── Titanic_Survival_Analysis.ipynb
└── docs/img/                # SVG charts used in this README
```

## Dataset Source

Kaggle. *Titanic - Machine Learning from Disaster* [Data set]. <https://www.kaggle.com/c/titanic/data>

The dataset is not redistributed here because its redistribution terms were not verified. Download it from Kaggle under the competition's terms.
