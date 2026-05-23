# Customer Churn Dashboard

An end-to-end MLOps project for predicting customer churn using Machine Learning, Streamlit, and MLflow.

---

## Live Demo

https://customer-churn-dashboard.streamlit.app

---

## Project Overview

This project helps telecom companies identify customers who are likely to churn and provides insights for customer retention strategies.

The dashboard includes:

- Customer analytics
- Churn prediction
- Revenue insights
- Interactive visualizations
- MLflow experiment tracking

---

## Features

- AI-based customer churn prediction
- Interactive Streamlit dashboard
- Customer analytics and visualizations
- Revenue protection insights
- MLflow integration
- Docker support
- Kubernetes deployment
- CI/CD pipeline
- DVC integration

---

## Dashboard Sections

### Advanced Customer Analytics

- Analyze customer behavior
- Feature-based visualizations
- Correlation heatmaps

### AI Churn Prediction

- Predict customer churn probability
- Risk classification
- Interactive prediction interface

### Revenue Protection Insights

- Revenue at risk analysis
- Retention improvement simulation
- Revenue protection estimation

---

## Key Results

| Metric | Result |
|---|---|
| Model Accuracy | 88%+ |
| AUC Score | 0.85+ |
| Revenue Protected | $584,350 |
| Annual Revenue Risk | $1,669,570 |
| Customer Segments | 4 |

---

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Scikit-learn
- MLflow
- Docker
- Kubernetes
- DVC
- GitHub Actions

---

## Project Structure

```bash
customer-churn-dashboard/
│
├── app.py
├── src/
├── reports/
├── notebooks/
├── k8s/
├── Dockerfile
├── dvc.yaml
├── requirements.txt
└── README.md
```

---

## Run Locally

### Clone Repository

```bash
git clone https://github.com/charan-90395/customer-churn-dashboard.git
cd customer-churn-dashboard
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Streamlit App

```bash
streamlit run app.py
```

### Run MLflow

```bash
mlflow ui --workers 1
```

Open:

```text
http://127.0.0.1:5000
```

---

## Docker

```bash
docker build -t churn-dashboard .
docker run -p 8501:8501 churn-dashboard
```

---

## Kubernetes

```bash
kubectl apply -f k8s/
```

---

## MLflow Tracking

MLflow is used for:

- Experiment tracking
- Parameter logging
- Metric logging
- Model management

---

## Author

Charan Prakash Banda

GitHub:
https://github.com/charan-90395
