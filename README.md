# Feature Engineering
Trained classification models on customer behavior data to predict bank customer churn. The Random Forest model achieved the best initial performance, with an F1-score of 57%. Evaluated upsampling, downsampling, and class-weighting techniques to address class imbalance. Upsampling the churned customers in the training dataset improved the F1-score from 57% to 60.2%.

Identified the most influential predictive features as Age (24.8%), Number of Bank Products (15.1%), and Account Balance (13.7%). Exploratory data analysis revealed that retained customers had an average age of 37.4 and were predominantly male, while churned customers had an average age of 44.8 and were predominantly female.
## Overview

Feature engineering improves model performance by converting raw data into informative numerical representations. This project can contain experiments and utilities for:

- Handling missing values
- Encoding categorical variables
- Scaling and normalizing numerical features
- Creating interaction and domain-specific features
- Detecting and handling outliers
- Selecting relevant features
- Preventing data leakage

## Project Structure

```text
.
├── data/              # Raw and processed datasets
├── notebooks/         # Data exploration and feature experiments
├── src/               # Reusable preprocessing and feature pipelines
├── tests/             # Tests for feature engineering logic
└── README.md
```

## Getting Started

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Install project dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start exploring or running the project's notebooks and scripts.

## Recommended Workflow

1. Explore the data and identify feature types.
2. Split data before fitting preprocessing steps.
3. Build transformations with scikit-learn pipelines.
4. Evaluate features using cross-validation.
5. Compare baseline and engineered-feature performance.
6. Export the finalized preprocessing pipeline for reuse.

## Example Pipeline

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric_features = ["age", "income"]
categorical_features = ["country", "plan"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_features,
        ),
    ]
)
```

## Best Practices

- Keep raw data unchanged.
- Fit preprocessing steps only on training data.
- Record assumptions and transformations.
- Use consistent train, validation, and test schemas.
- Test transformations and handle unseen categories explicitly.
- Avoid using target or future information as an input feature.

## License

Add the license that applies to this project.
