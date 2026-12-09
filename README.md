# Heart Disease Prediction System Using Artificial Neural Networks (ANN)

## 1. Project Overview

This project focuses on the development of a Heart Disease Prediction System using Artificial Neural Networks (ANN) and Machine Learning techniques.

The system uses patient health-related data to predict the likelihood of heart disease. It combines ANN model development, model training, predictive analysis, and a Streamlit-based web application.

## 2. Project Objectives

- Develop an Artificial Neural Network model for heart disease prediction.
- Perform data preprocessing and feature scaling.
- Train and evaluate the ANN model.
- Save trained models for future predictions.
- Develop a predictive system using the trained model.
- Integrate the prediction functionality into a Streamlit web application.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Jupyter Notebook | Model development and experimentation |
| TensorFlow / Keras | Artificial Neural Network development |
| Pandas | Data manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Data preprocessing and scaling |
| Streamlit | Web application development |
| H5 | Saving trained ANN models |
| Pickle | Saving the feature scaler |

## 4. Project Structure

```text
heart-disease-prediction/
│
├── HeartPredictiveModel.ipynb
├── HeartModel&Streamlit.ipynb
├── heart_app.py
├── heart.csv
├── heart_model.h5
├── heartmodel.h5
├── scaler.pkl
└── README.md
```

## 5. Project Components

### A. ANN Predictive Model

`HeartPredictiveModel.ipynb`

This notebook contains the development of the Artificial Neural Network predictive model, including data preparation, model training and prediction.

### B. ANN Model and Streamlit Integration

`HeartModel&Streamlit.ipynb`

This notebook contains the ANN model and its integration with the Streamlit application workflow.

### C. Streamlit Application

`heart_app.py`

This Python file contains the Streamlit application for interacting with the heart disease prediction system.

### D. Dataset

`heart.csv`

The dataset used for developing and training the heart disease prediction model.

### E. Saved Model Files

- `heart_model.h5`
- `heartmodel.h5`

These files contain saved ANN models used in the project.

### F. Feature Scaler

`scaler.pkl`

Stores the fitted feature scaler used during data preprocessing and prediction.

## 6. Installation and Setup

Clone the repository:

```bash
git clone https://github.com/joyndash/heart-disease-prediction.git
```

Navigate to the project directory:

```bash
cd heart-disease-prediction
```

Install the required libraries:

```bash
pip install pandas numpy scikit-learn tensorflow streamlit matplotlib seaborn jupyter
```

## 7. Running the Application

Launch the Streamlit application using:

```bash
streamlit run heart_app.py
```

The application will open in your web browser.

## 8. Model Development Workflow

1. Dataset loading and exploration.
2. Data preprocessing.
3. Feature scaling.
4. Splitting data into training and testing sets.
5. ANN architecture development.
6. Model training.
7. Model evaluation.
8. Saving the trained model.
9. Integrating the model into the predictive application.

## 9. Disclaimer

This project is developed for educational and research purposes. Its predictions should not be used as a substitute for professional medical diagnosis or clinical advice.

## 10. Author

**Joy Ndanu Mweu**

GitHub: [@joyndash](https://github.com/joyndash)

Project: [Heart Disease Prediction](https://github.com/joyndash/heart-disease-prediction)
