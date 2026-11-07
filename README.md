# ExoRank 2.0

Exoplanet Candidate Intelligence and Astronomical
Decision-Support Research Platform.

## Overview

ExoRank combines NASA Kepler Objects of Interest data,
machine-learning classification, candidate prioritisation,
and scientific orbital visualisation.

## Scientific interpretation

Model classification scores support comparative candidate
prioritisation. They do not independently confirm planets,
replace NASA catalogue dispositions, or establish habitability.

The research validation uses host-disjoint out-of-fold
evaluation. The deployed classifier is refitted on the
complete research cohort.

Orbital visualisations may include explicitly stated
illustrative assumptions.

## Running locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start Streamlit:

```bash
streamlit run app.py
```

## Deployment

The project can be prepared for Streamlit Community Cloud
after dependency verification, external data access tests,
and manual acceptance testing.

## Research affiliation

University of Hertfordshire — Data Science Project.

NASA Exoplanet Archive is a scientific data source.
