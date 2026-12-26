# Customer Segmentation Web App

A simple, full-stack web application that serves predictions from an existing **K-Means clustering** customer segmentation model using **FastAPI** and **Vanilla TypeScript (Vite)**.

> **Important Note on Existing Artifacts:**
> The notebook in this repository is named `Analysis_Model.ipynb` and ends mid-line at `df["Age"] = 2025 - `, without model-fitting or cluster-labeling cells. The exact feature schema, order, scaling parameters, and cluster count were verified directly by inspecting `scaler.pkl`, `kmeans_model.lib`, and `dataset.csv`. No model retraining or modification was performed.

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn, Pydantic, Joblib, NumPy, Pandas, Scikit-learn
- **Frontend:** HTML5, CSS3, TypeScript (Vanilla), Vite
- **Saved ML Artifacts:** `scaler.pkl` (`StandardScaler`) and `kmeans_model.lib` (`KMeans`)

## Architecture

```text
customer-segmentation/
├── Analysis_Model.ipynb     # Original exploratory notebook (unmodified)
├── dataset.csv              # Original dataset (2,240 rows; 2,216 after dropna)
├── download-ds.py           # Dataset download helper script
├── kmeans_model.lib         # Pre-trained K-Means model (5 clusters, unmodified)
├── scaler.pkl               # Pre-fitted StandardScaler (7 features, unmodified)
├── backend/
│   ├── main.py              # FastAPI app, startup artifact loading, endpoints, CORS
│   ├── schemas.py           # Pydantic request/response schemas and feature order
│   └── requirements.txt     # Backend dependencies
├── frontend/
│   ├── index.html           # Dashboard markup
│   ├── styles.css           # Responsive dashboard styling
│   ├── src/
│   │   └── main.ts          # Dynamic form generation, validation, API integration
│   ├── tsconfig.json        # TypeScript configuration
│   ├── vite.config.ts       # Vite dev/preview server configuration
│   └── package.json         # Frontend scripts and dev dependencies
└── README.md
```

The frontend communicates with the FastAPI backend over HTTP (`/api/health` and `/api/predict`). Model artifacts are loaded **once** at backend startup via FastAPI's `lifespan` handler and are never exposed directly to the browser.

## Model Artifacts & Discovered Features

### `scaler.pkl` (`StandardScaler`)
- **Fitted input type:** Pandas DataFrame (verified via `feature_names_in_`)
- **Samples seen:** `2216` (matches `dataset.csv` after `dropna()`)
- **Exact feature order (7 features):**
  1. `Age` — Customer age in years (`2025 - Year_Birth`; dataset range `29`–`132`, mean `56.18`)
  2. `Income` — Annual household income (dataset range `1,730`–`666,666`, mean `52,247.25`)
  3. `Total_Spending` — Sum of `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, and `MntGoldProds` (dataset range `5`–`2,525`, mean `607.08`)
  4. `NumWebPurchases` — Purchases made through the website (dataset range `0`–`27`, mean `4.09`)
  5. `NumStorePurchases` — Purchases made in stores (dataset range `0`–`13`, mean `5.80`)
  6. `NumWebVisitsMonth` — Website visits in the last month (dataset range `0`–`20`, mean `5.32`)
  7. `Recency` — Days since last purchase (dataset range `0`–`99`, mean `49.01`)

### `kmeans_model.lib` (`KMeans`)
- **Fitted input type:** NumPy array (output of `scaler.transform()`)
- **Number of clusters:** `5` (`Cluster 0` through `Cluster 4`)
- **Cluster sizes in training data:** `{0: 563, 1: 420, 2: 334, 3: 550, 4: 349}`
- **Inertia:** `7567.26`
- **Cluster labels:** Neutral labels (`Cluster 0`–`Cluster 4`) are used because the notebook does not define business names for each cluster.

### Compatibility Notes
The existing artifacts in this workspace were saved with Python `3.14.4`, `scikit-learn 1.10.0`, `numpy 2.5.5`, `pandas 3.1.2`, and `joblib 1.6.0`. Running the backend from the existing `venv/` loads both files with **no compatibility warnings**. Passing inputs as a Pandas DataFrame with exact column names to `scaler.transform()` avoids scikit-learn feature-name warnings.

## Prediction Workflow

1. User enters the 7 customer features into the dashboard form.
2. Frontend validates required values, numeric format, whole-number constraints, and allowed ranges, then sends `POST /api/predict`.
3. FastAPI validates the JSON body with Pydantic (`CustomerInput`, rejecting missing values, booleans, `NaN`/`Inf`, extra fields, and out-of-range values).
4. Backend constructs a 1-row Pandas DataFrame in the exact `FEATURE_ORDER`.
5. Saved `StandardScaler` transforms the DataFrame into a scaled NumPy array.
6. Saved `KMeans` model predicts the nearest cluster ID (`0`–`4`).
7. Backend returns `cluster_id`, neutral `cluster_label`, validated `inputs`, and a brief explanation.

## Installation

### Prerequisites
- Python 3.10+ (project `venv` uses Python 3.14.4)
- Node.js 18+ and npm

### 1. Backend Setup

Using the existing virtual environment in the project root:

```bash
source venv/bin/activate
pip install -r backend/requirements.txt
```

### 2. Frontend Setup

```bash
cd frontend
npm install
```

## Running the Application

Open two terminals from the project root directory.

### Start the Backend (FastAPI + Uvicorn)

```bash
source venv/bin/activate
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

- Health check: `http://127.0.0.1:8000/api/health`
- Interactive API docs: `http://127.0.0.1:8000/docs`

### Start the Frontend (Vite + TypeScript)

```bash
cd frontend
npm run dev
```

- App URL: `http://127.0.0.1:5173`

To point the frontend at a different backend URL, set `VITE_API_BASE_URL` before running Vite (for example, `VITE_API_BASE_URL=http://localhost:8000 npm run dev`).

### Build Frontend for Production

```bash
cd frontend
npm run build
npm run preview
```

## Example Prediction Request

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 55,
    "Income": 58138,
    "Total_Spending": 1617,
    "NumWebPurchases": 8,
    "NumStorePurchases": 4,
    "NumWebVisitsMonth": 7,
    "Recency": 58
  }'
```

Example response:

```json
{
  "cluster_id": 1,
  "cluster_label": "Cluster 1",
  "inputs": {
    "Age": 55,
    "Income": 58138.0,
    "Total_Spending": 1617.0,
    "NumWebPurchases": 8,
    "NumStorePurchases": 4,
    "NumWebVisitsMonth": 7,
    "Recency": 58
  },
  "explanation": "This prediction assigns the customer to Cluster 1 (out of 5 clusters learned by the K-Means model) by standardizing the 7 input features with the saved scaler and selecting the nearest cluster centroid."
}
```

## Screenshots

_Add screenshots of the dashboard here once captured._

- **Input Form & Service Status:** `docs/screenshots/input-form.png` (placeholder)
- **Prediction Result Card:** `docs/screenshots/prediction-result.png` (placeholder)
