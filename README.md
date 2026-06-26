# Credit Scoring Model

An academic Machine Learning project that assesses the creditworthiness of loan applicants based on their financial and demographic history.

## Objective
Develop a machine learning model to support lending decisions (Approve/Reject) by predicting whether an applicant represents a "Good" or "Bad" credit risk.

## Dataset
This project uses the **German Credit Data** from the UCI Machine Learning Repository. It contains 1,000 instances with 20 categorical/symbolic attributes. 

## Technology Stack
- **Backend (ML Pipeline & API):** Python, Pandas, Scikit-learn, FastAPI, Uvicorn
- **Frontend (Presentation UI):** React, TypeScript, Vite, Tailwind CSS

## Project Structure
```
CreditScoringModel/
├── backend/
│   ├── app.py             # FastAPI entry point
│   ├── preprocess.py      # Data loading, cleaning, encoding, and scaling
│   ├── train.py           # Model training and selection (Random Forest/Logistic Regression)
│   ├── evaluate.py        # Model evaluation metrics computation
│   ├── predict.py         # Prediction logic using saved artefacts
│   ├── data/              # Raw datasets
│   └── models/            # Saved model, scaler, and artefacts
├── frontend/
│   ├── src/
│   │   ├── components/    # UI Components (InputForm, Results, Dashboard)
│   │   ├── App.tsx        # Main React container
│   │   └── main.tsx       # React DOM entry
│   └── package.json       # Frontend dependencies
└── requirements.txt       # Backend dependencies
```

## Setup Instructions

### 1. Backend (Machine Learning API)
Navigate to the `backend` directory and install the requirements:
```bash
cd backend
pip install -r ../requirements.txt
```

Start the FastAPI server (it will automatically download the dataset and train the models on the first request if they don't exist):
```bash
uvicorn app:app --reload --port 8000
```
The API runs at `http://127.0.0.1:8000`

### 2. Frontend (User Interface)
Open a new terminal, navigate to the `frontend` directory, install dependencies, and start the development server:
```bash
cd frontend
npm install
npm run dev
```
The UI runs at `http://localhost:5173`

## Machine Learning Pipeline
1. **Preprocessing:** Categorical variables are mapped to human-readable strings and One-Hot Encoded. Numerical variables are scaled using `StandardScaler`.
2. **Training:** Evaluates both Logistic Regression and Random Forest Classifiers. The best model is selected based on the ROC-AUC score on a 20% holdout test set.
3. **Evaluation:** Computes and displays Accuracy, Precision, Recall, F1-Score, ROC-AUC, a Confusion Matrix, and a full Classification Report.
