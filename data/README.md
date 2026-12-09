# Data

This folder is intentionally empty in the repository. The notebook expects the original Kaggle file at:

```
data/train.csv
```

## How to get it

1. Open the Kaggle competition page: <https://www.kaggle.com/c/titanic/data>
2. Sign in, accept the competition rules if prompted, and download `train.csv`.
3. Save it in this folder as `data/train.csv` without modifying it.

The notebook reads it with the relative path `../data/train.csv`, so run it from the `notebooks/` folder.

## Why the file is not included

The dataset belongs to Kaggle's *Titanic - Machine Learning from Disaster* competition. Its redistribution terms could not be verified, so the raw file is not republished here. `.gitignore` keeps `data/*.csv` out of version control.

## Expected file

- 891 rows and 12 columns: PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked
- Target column: `Survived` (0 = did not survive, 1 = survived)
