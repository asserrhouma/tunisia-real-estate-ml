# Tunisia Real Estate ML

An evolving machine-learning engineering project for exploring and predicting
Tunisian real-estate listing prices.

This repository currently contains the cleaned **academic baseline**. The next
iteration will separate rental and sale use cases, create reproducible training
pipelines, expose predictions through FastAPI, add automated tests, and package
the application with Docker.

## Current status

**Version:** `0.1.0 — baseline reconstruction`

The original experiment:

- explored a Tunisian property-listing dataset;
- removed price and surface outliers using the IQR rule;
- compared Linear Regression, Random Forest, and Gradient Boosting;
- evaluated predictions with MAE, RMSE, and R²;
- demonstrated the workflow through a Streamlit application.

Results reported in the original academic experiment are preserved as historical
baseline results. They have not yet been independently reproduced through the new
repository structure.

## Important limitations

The baseline is not presented as a production system.

- Rental and sale listings are currently mixed in one target.
- The experiment uses a random train/test split instead of a temporal validation.
- Training and inference are performed inside the Streamlit application.
- The preprocessing steps and model are not yet saved as one versioned pipeline.
- Prediction uncertainty is not yet implemented.
- Geographic and market-segment error analysis still needs to be added.
- Research novelty claims and literature references require a separate audit.

## Repository structure

```text
.
├── app/                  # Baseline Streamlit application
├── data/                 # Local data instructions; datasets are ignored
├── docs/                 # Architecture and project documentation
├── models/               # Generated model artifacts are ignored
├── notebooks/            # Clean baseline exploration notebook
├── src/real_estate_ml/   # Reusable Python package
├── tests/                # Automated tests
├── .github/workflows/    # Continuous integration
├── pyproject.toml
└── README.md
```

## Local setup

Python 3.11 or 3.12 is recommended.

```bash
git clone https://github.com/asserrhouma/tunisia-real-estate-ml.git
cd tunisia-real-estate-ml

python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install the project:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Download the dataset as explained in [`data/README.md`](data/README.md).

Run the baseline application:

```bash
streamlit run app/streamlit_app.py
```

Run the tests:

```bash
pytest
```

Run static checks:

```bash
ruff check .
```

## Planned V2 milestones

1. Define separate rental and sale prediction problems.
2. Add schema validation and reproducible data preparation.
3. Establish simple baselines before advanced models.
4. Build a scikit-learn preprocessing and modeling pipeline.
5. Add cross-validation and temporal validation where possible.
6. Measure errors by governorate, property type, and price range.
7. Save versioned model artifacts and metadata.
8. Add a FastAPI inference service.
9. Connect Streamlit to the API rather than training in the UI.
10. Add Docker, CI, model documentation, and a live deployment.

## Author

**Asser Rhouma**  
Data Science & AI Engineering student  
École Polytechnique de Sousse

## Acknowledgements

Academic supervision: **Dr. F. SBIAA**

Dataset attribution and licensing details will be documented before the first
public release.
