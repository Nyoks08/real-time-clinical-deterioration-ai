
# Clinical Deterioration and Mortality Prediction
## Machine Learning Research and Engineering Prototype

![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-green)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![BigQuery](https://img.shields.io/badge/Data-BigQuery-4285F4)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

## 1. Project Overview

This project investigates the application of machine learning to
clinical deterioration and mortality risk prediction using structured
clinical data.

The broader research objective is to explore how clinical information,
including demographic characteristics and physiological measurements,
can be transformed into reproducible patient-level risk estimates that
may inform future clinical decision-support research.

The current implementation combines retrospective machine learning
model development, comparative model evaluation, probability
calibration, a modular inference pipeline, a FastAPI backend, and an
interactive HTML-based research dashboard.

This repository represents an ongoing research and engineering
prototype rather than a clinically validated or production-ready
healthcare application.

The currently implemented prediction target is mortality. Prospective
clinical deterioration prediction and continuously updated risk
estimation remain directions for further research.

---

## 2. Research Objectives

- Investigate structured clinical variables for mortality risk
  prediction.

- Develop and compare interpretable statistical models and nonlinear
  machine learning approaches.

- Evaluate model discrimination and probability calibration.

- Examine the implications of classification thresholds for
  risk-based decision-support research.

- Develop a reproducible inference pipeline using previously trained
  machine learning artifacts.

- Explore the integration of predictive models into modular software
  applications through REST APIs and interactive interfaces.

- Investigate temporal feature availability, data leakage, clinical
  applicability, and responsible healthcare AI deployment.

---

## 3. Dataset and Data Governance

The project builds on clinical data research involving the eICU
Collaborative Research Database and BigQuery-based data extraction.

The research workflow includes SQL-based cohort preparation,
structured clinical feature engineering, missing-value handling,
model development, and retrospective evaluation.

The underlying clinical dataset is not included in this repository.
Access to credentialed clinical datasets is subject to the applicable
training, authorization, licensing, and data-use requirements.

Restricted clinical datasets, patient-level records, authentication
credentials, and trained model artifacts are retained outside the
public repository unless their redistribution is explicitly permitted.

Synthetic inputs are used when demonstrating the application
interface and testing local inference.

---

## 4. Technical Architecture

The project separates data engineering, machine learning inference,
service integration, and frontend visualization.

```mermaid
flowchart TD
    A[Credentialed Clinical Data] --> B[BigQuery and SQL Extraction]
    B --> C[Data Preprocessing]
    C --> D[Feature Engineering]
    D --> E[Model Training and Evaluation]
    E --> F[Probability Calibration]
    F --> G[Saved Model Artifacts]

    H[Synthetic Feature Input] --> I[HTML Research Dashboard]
    I --> J[FastAPI Prediction Endpoint]
    J --> K[Feature Alignment and Imputation]
    G --> K
    K --> L[XGBoost Inference]
    L --> M[Isotonic Calibration]
    M --> N[Structured Prediction Response]
    N --> I
```

The inference application uses previously trained local model
artifacts, avoiding the need to retrain the model for every
prediction request.

---

## 5. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Extraction | Google BigQuery, SQL |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Baseline Model | Logistic Regression |
| Probability Calibration | Isotonic Regression |
| Model Serialization | Joblib |
| Backend | FastAPI |
| Application Server | Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| API Documentation | Swagger UI |
| Version Control | Git, GitHub |
| Development Environment | VS Code, Jupyter Notebook |

---

## 6. Clinical Feature Engineering

The current saved XGBoost model uses the following 12 features.

| Feature | Description |
|---|---|
| `age` | Patient age |
| `gender` | Encoded demographic variable |
| `hospitaladmitoffset` | Hospital admission time offset |
| `hospitaldischargeoffset` | Hospital discharge time offset |
| `mean_hr` | Mean heart rate |
| `max_hr` | Maximum heart rate |
| `min_hr` | Minimum heart rate |
| `mean_resp` | Mean respiratory rate |
| `mean_spo2` | Mean oxygen saturation |
| `mean_temp` | Mean temperature |
| `temp_missing` | Temperature missingness indicator |
| `resp_missing` | Respiratory measurement missingness indicator |

The inference pipeline preserves the original training feature
ordering and uses saved training-set medians for missing-value
imputation.

Feature units, categorical encodings, missingness definitions, and
aggregation windows must be interpreted consistently with the
original training methodology.

### Temporal Feature Availability

The hospital discharge offset and aggregated physiological
measurements may contain information unavailable at an earlier
clinical prediction point.

Therefore, the existing model is treated as a retrospective
research model. Further methodological review and feature redesign
are necessary before establishing a prospective prediction horizon.

This limitation is a central consideration in the project's
ongoing development.

---

## 7. Machine Learning Methodology

### Logistic Regression

Logistic regression was developed as a baseline classification
approach for comparison with nonlinear ensemble learning.

### XGBoost

XGBoost was investigated as a gradient-boosted classification
approach capable of modeling nonlinear relationships among
structured clinical variables.

### Isotonic Probability Calibration

An isotonic regression calibrator was developed to transform
the base XGBoost model's predicted probabilities.

The inference pipeline follows this sequence:

1. Validate and align input features.
2. Apply saved missing-value imputation parameters.
3. Generate the raw XGBoost probability.
4. Apply the saved isotonic calibrator.
5. Return calibrated and uncalibrated probabilities.
6. Apply an experimental classification threshold.

The current threshold is 0.50. This is an experimental
configuration, not a clinically validated intervention threshold.

---

## 8. Historical Model Evaluation

The following results were recovered from previously saved
model evaluation artifacts.

| Model | Validation ROC-AUC | Test ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.8813 | 0.9220 |
| XGBoost — Uncalibrated | 0.8542 | 0.9462 |
| XGBoost — Isotonic Calibrated | 0.9016 | 0.9464 |

### Probability Calibration Evaluation

| Model | Validation Brier Score | Test Brier Score |
|---|---:|---:|
| XGBoost — Uncalibrated | 0.05458 | 0.04897 |
| XGBoost — Isotonic Calibrated | 0.04360 | 0.04954 |

The historical results indicate that the calibrated XGBoost model
achieved the highest recorded test ROC-AUC.

Isotonic calibration improved the validation Brier score but did
not improve the test Brier score. This highlights the importance
of evaluating calibration performance across independent
evaluation subsets rather than assuming uniform improvements.

### Interpretation of Results

These figures are historical, internally recorded research
results. They have not been independently reproduced during
the current software integration phase.

Potential temporal leakage, cohort construction, data partitioning,
calibration methodology, and generalizability require further
verification.

The reported metrics should not be interpreted as evidence of
clinical effectiveness or prospective deployment readiness.

---

## 9. Inference Pipeline

The core machine learning inference functionality is implemented
in `src/predict.py`.

The module:

- Loads previously trained XGBoost model artifacts.
- Loads the saved isotonic calibration object.
- Retrieves the original training feature names and ordering.
- Applies saved training-set median imputation.
- Generates raw and calibrated model probabilities.
- Returns a structured experimental prediction response.

The inference engine has been successfully executed locally
using an aggregate-based technical smoke-test input.

No additional model retraining was required for this integration.

The application does not substitute simulated probabilities
when trained model artifacts are unavailable.

---

## 10. FastAPI Backend

The backend provides a modular REST API for communicating
with the trained machine learning model.

### API Components

| File | Responsibility |
|---|---|
| `api/app.py` | Application initialization and dashboard serving |
| `api/routes.py` | HTTP request routing and error handling |
| `api/schemas.py` | Request and response validation |
| `api/services.py` | Application-level prediction service |
| `src/predict.py` | Model loading, preprocessing and inference |

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Verify availability of model artifacts |
| POST | `/predict` | Request experimental mortality inference |
| GET | `/dashboard` | Interactive research dashboard |
| GET | `/docs` | Swagger API documentation |

The backend returns an error if the required model artifacts
are unavailable rather than presenting simulated results
as outputs from a trained model.

---

## 11. Interactive Research Dashboard

The frontend is implemented using HTML, CSS, and JavaScript.

The dashboard includes:

- Structured input fields corresponding to the 12 model features.
- Live API connectivity and model availability checks.
- Raw and calibrated probability displays.
- Experimental classification output.
- Historical model performance comparisons.
- Session-level prediction history.
- Explicit research-use limitations.

The frontend communicates with the FastAPI prediction endpoint
to retrieve model inference results.

The dashboard and health endpoints have been successfully
served in the local development environment. Further
end-to-end testing is ongoing.

The interface is intended for technical demonstration and
research exploration, not clinical decision-making.

---

## 12. Repository Structure

```text
real-time-clinical-deterioration-ai/
│
├── api/
│   ├── app.py
│   ├── routes.py
│   ├── schemas.py
│   └── services.py
│
├── artifacts/
│   ├── inference_config.json
│   └── metrics_summary.json
│
├── frontend/
│   └── hospital_deterioration_demo.html
│
├── src/
│   ├── bq_client.py
│   ├── config.py
│   ├── evaluate.py
│   ├── features.py
│   ├── predict.py
│   ├── preprocess.py
│   ├── query_data.py
│   ├── train.py
│   └── utils.py
│
├── notebooks/
├── sql/
├── streaming/
├── docs/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

Some research, streaming, training, and testing modules
remain under development.

The repository structure is subject to further refinement as
the project progresses.

---

## 13. Local Installation and Execution

### Clone the Repository

```bash
git clone https://github.com/Nyoks08/real-time-clinical-deterioration-ai.git
cd real-time-clinical-deterioration-ai
```

### Create a Virtual Environment

```powershell
python -m venv .venv
```

### Activate the Virtual Environment on Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

The inference application requires the following core packages:

```bash
pip install pandas numpy scikit-learn xgboost joblib fastapi uvicorn
```

Dependency versions should match the environment in which the
model artifacts were created. Environment reproducibility
and dependency pinning remain under review.

### Required Local Model Artifacts

The following previously trained artifacts must be available
in the local `models/trained/` directory:

```text
models/
└── trained/
    ├── feature_columns.pkl
    ├── train_medians.pkl
    ├── xgboost_base_model.pkl
    └── xgboost_isotonic_calibrator.pkl
```

These artifacts are not distributed through the public
repository at present.

Consequently, cloning this repository does not by itself
provide a ready-to-run trained model.

Only authorized and trusted model artifacts should be
loaded using Joblib.

### Start the FastAPI Server

```bash
python -m uvicorn api.app:app --reload
```

### Access the Application

| Interface | Local URL |
|---|---|
| Research Dashboard | http://127.0.0.1:8000/dashboard |
| Swagger API Documentation | http://127.0.0.1:8000/docs |
| API Health Check | http://127.0.0.1:8000/health |

---

## 14. Example API Request

The following artificial example illustrates the expected
input schema. It does not represent an actual patient.

```json
{
    "age": 65,
    "gender": 1,
    "hospitaladmitoffset": -320,
    "hospitaldischargeoffset": 6100,
    "mean_hr": 83,
    "max_hr": 109,
    "min_hr": 62,
    "mean_resp": 19,
    "mean_spo2": 97,
    "mean_temp": 37,
    "temp_missing": 0,
    "resp_missing": 0
}
```

Submit the example through the dashboard or the
`POST /predict` endpoint in Swagger UI.

The response contains the model name, prediction target,
raw probability, calibrated probability, experimental
decision threshold, predicted class, and research-use warning.

---

## 15. Current Development Status

### Completed Research and Engineering Components

- Historical comparative model development and evaluation.
- Saved XGBoost classifier and isotonic calibration object.
- Recovery and verification of local model artifacts.
- Implementation of modular model inference.
- Successful local model inference smoke test.
- FastAPI application and prediction service implementation.
- HTML-based research dashboard implementation.
- Successful local dashboard and API health endpoint responses.

### Ongoing Development

- End-to-end dashboard prediction testing.
- Verification of original training and evaluation methodology.
- Review of temporal feature availability and possible leakage.
- Reproducible dependency management.
- Automated unit and integration tests.
- Documentation of feature definitions and extraction windows.
- Review of existing streaming components.
- Evaluation of operational suitability.

---

## 16. Limitations and Responsible AI Considerations

Several important limitations remain:

- The current model is retrospective.
- Potential temporal leakage requires investigation.
- The mortality prediction target is not equivalent to all
  forms of clinical deterioration.
- The prediction horizon requires explicit verification.
- External validation has not been established.
- The experimental threshold is not clinically validated.
- Calibration performance requires further assessment.
- Real-time clinical data ingestion is not fully integrated.
- The system has not been deployed or validated in a
  healthcare delivery setting.
- Clinical effectiveness and patient outcome improvements
  have not been demonstrated.

Future development will require appropriate clinical
collaboration, data governance, privacy and security controls,
prospective validation, and systematic evaluation of
generalizability across clinical settings.

---

## 17. Future Research Directions

- Define clinically meaningful prediction points and horizons.
- Exclude or redesign features unavailable at prediction time.
- Develop time-aware clinical feature engineering methods.
- Evaluate temporal and patient-level data partitioning.
- Investigate threshold selection and decision utility.
- Assess discrimination and calibration across patient subgroups.
- Explore external validation using independent clinical datasets.
- Investigate event-driven clinical data ingestion.
- Develop model monitoring and reproducible inference workflows.
- Explore integration with interoperable healthcare systems.
- Investigate secure and cost-effective cloud deployment.

---

## 18. Research Context

This project forms part of my broader research interests
at the intersection of artificial intelligence, clinical
informatics, healthcare data analytics, and predictive modeling.

It complements my separate research on 30-day hospital
readmission prediction using MIMIC-IV and my ongoing work
on the TRACE-30 research framework.

Together, these projects explore the methodological and
engineering challenges involved in translating clinical
machine learning research into responsible and reproducible
decision-support prototypes.

---

## Author

**Hellen N. Jesino**

M.S. Data Analytics  
The Catholic University of America  
School of Engineering

Research Interests:

- Healthcare Artificial Intelligence
- Clinical Machine Learning
- Clinical Natural Language Processing
- Clinical Informatics
- Hospital Readmission Prediction
- Clinical Deterioration Modeling
- Machine Learning Engineering

GitHub: https://github.com/Nyoks08

---

## Disclaimer

This repository is intended for academic research, technical
demonstration, and educational purposes.

It is not a medical device, has not been clinically validated,
and must not be used for patient diagnosis, treatment,
clinical triage, or medical decision-making.
