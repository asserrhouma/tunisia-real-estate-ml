# Engineering roadmap

## Milestone 0 — Repository reset

- [x] Create a clean source layout
- [x] Strip notebook outputs and local paths
- [x] Add packaging, tests, linting, and CI
- [x] Document current limitations honestly
- [ ] Reproduce the baseline from a fresh environment

## Milestone 1 — Problem definition

- [ ] Audit values in `Nature` and `Type of Real Estate`
- [ ] Define rental and sale cohorts
- [ ] Decide which property types have enough observations
- [ ] Create naive median baselines
- [ ] Define success metrics and acceptable error by segment

## Milestone 2 — Reproducible training

- [ ] Create data-loading and schema-validation functions
- [ ] Build a scikit-learn `ColumnTransformer`
- [ ] Train separate candidate models
- [ ] Add cross-validation and temporal validation
- [ ] Save model, schema, metrics, and training metadata

## Milestone 3 — Serving

- [ ] Build a FastAPI prediction endpoint
- [ ] Add request and response validation
- [ ] Connect Streamlit to FastAPI
- [ ] Add API tests and error handling

## Milestone 4 — Delivery

- [ ] Add Dockerfiles and Docker Compose
- [ ] Add model and data cards
- [ ] Create an architecture diagram
- [ ] Add screenshots and a short demo
- [ ] Deploy a public demonstration
