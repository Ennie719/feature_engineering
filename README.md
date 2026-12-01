# Feature Engineering

Explored a bank customer dataset, performed data preprocessing, and selected relevant features to develop machine learning models for customer churn prediction.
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
