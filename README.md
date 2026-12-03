# ⚕️ Healthora – Explainable AI-Based Multi-Disease Prediction System

<p align="center">
  <strong>An intelligent health risk-screening application powered by Machine Learning and Explainable AI.</strong>
</p>

<p align="center">
  <a href="https://healthora.streamlit.app/">🌐 Live Demo</a> •
  <a href="https://github.com/saindhaviselvam2008-svg/Healthora">💻 GitHub Repository</a>
</p>

---

## 🩺 Overview

**Healthora** is an AI-powered preliminary health risk-screening application designed to predict the likelihood of three major health conditions: **Diabetes, Heart Disease, and Chronic Kidney Disease (CKD).**

Built using Python, Streamlit, and Machine Learning, Healthora allows users to enter relevant health parameters and receive model-generated predictions.

Going beyond conventional prediction systems, Healthora integrates **Explainable AI (XAI) using SHAP** to help users understand how individual input features contribute to the model's predictions.

It also features an interactive **3D human anatomy visualization**, creating a more engaging way to explore the organs associated with the supported health conditions.

The goal is to make preliminary health-risk information more understandable through an interactive and explainable application.

## ✨ Key Features

### 1. Multi-Disease Prediction
- Diabetes risk prediction.
- Heart Disease risk prediction.
- Chronic Kidney Disease (CKD) risk prediction.
- Separate trained Machine Learning models for each condition.
- User-friendly manual health parameter input.

### 2. Explainable AI with SHAP
- Provides feature-contribution explanations for predictions.
- Visualizes how individual input features influence the model output.
- Helps users understand which features contribute positively or negatively to the model's prediction.

### 3. Interactive 3D Human Anatomy
- Three-dimensional human anatomy visualization.
- Interactive exploration of relevant internal organs.
- Organ-focused visual experience for understanding the health conditions supported by Healthora.

### 4. User-Friendly Interface
- Built using Streamlit.
- Clean and interactive dashboard.
- Dedicated prediction pages for each disease.
- Visual prediction results and explanation charts.

## 🧠 Machine Learning Methodology

Healthora uses the **Random Forest Classifier** to build its disease prediction models.

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees to generate a final classification.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Algorithm | Random Forest Classifier |
| Number of Estimators | 150 |
| Random State | 42 |
| Class Weight | Balanced |
| Train-Test Split | 80:20 |
| Stratification | Enabled |

### Data Preprocessing

The project applies preprocessing techniques to prepare the datasets:

- **Missing Value Handling:** Median imputation for numerical features and most-frequent imputation for categorical features.
- **Categorical Encoding:** One-Hot Encoding.
- **Data Splitting:** Training and testing datasets are separated using an 80:20 split.
- **Class Balancing:** Balanced class weights are used to account for differences in class distribution.

Separate preprocessing and model pipelines are trained for the three prediction tasks.

### Explainability with SHAP

SHAP (SHapley Additive exPlanations) is used to interpret model predictions.

It helps illustrate the contribution of individual features to a prediction, making the system more transparent than a prediction-only application.

**Important:** SHAP explanations describe model behaviour; they do not establish medical causation.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Machine Learning | Scikit-learn |
| Prediction Algorithm | Random Forest Classifier |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Model Serialization | Joblib |
| 3D Visualization | Three.js |
| Graphics Rendering | WebGL |
| Datasets | Kaggle datasets |
| Deployment | Streamlit Community Cloud |
| Version Control | Git and GitHub |

## 🏗️ Project Architecture

Healthora follows a modular architecture that separates the user interface, data preprocessing, machine learning models, and prediction explanations.

```text
                 USER
                   |
                   v
          STREAMLIT DASHBOARD
                   |
        +----------+----------+
        |          |          |
        v          v          v
     Diabetes    Heart      Kidney
     Prediction  Prediction Prediction
        |          |          |
        v          v          v
     Random     Random     Random
     Forest     Forest     Forest
     Model      Model      Model
        |          |          |
        +----------+----------+
                   |
                   v
            PREDICTION RESULT
                   |
                   v
             SHAP EXPLANATION
                   |
                   v
             USER INTERFACE

        3D ANATOMY VISUALIZATION
        Three.js + WebGL
```

## 📂 Project Structure

```text
Healthora/
│
├── app.py
├── diabetes_page.py
├── heart_page.py
├── ckd_page.py
├── page_common.py
├── anatomy_viewer.py
├── organ_viewer.py
├── annotations.py
│
├── models/
│   ├── diabetes_model.pkl
│   ├── heart_model.pkl
│   └── ckd_model.pkl
│
├── datasets/
│   ├── diabetes_prediction_dataset.csv
│   ├── heart_cleveland_upload.csv
│   └── kidney_disease.csv
│
├── train_models.py
├── requirements.txt
├── .gitignore
│
└── README.md
```

## 🚀 Getting Started

Follow these steps to run Healthora locally.

### Prerequisites

- Python 3.11 or a compatible Python version.
- Git.
- A code editor such as Visual Studio Code.

### 1. Clone the Repository

```bash
git clone https://github.com/saindhaviselvam2008-svg/Healthora.git
```

### 2. Navigate to the Project Directory

```bash
cd Healthora
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 🌐 Live Application

Experience Healthora here:

**[https://healthora.streamlit.app/](https://healthora.streamlit.app/)**

The application is deployed using Streamlit Community Cloud and connected to this GitHub repository.

## 🎯 Project Objectives

- Apply Machine Learning techniques to preliminary health risk screening.
- Explore multiple disease prediction models within a single application.
- Improve prediction transparency through Explainable AI.
- Present health-related information through interactive visualizations.
- Develop an accessible and user-friendly AI-powered application.

## 🔮 Future Enhancements

Potential future improvements include:

- Expanding the system to support additional health conditions.
- Improving model performance through further experimentation and validation.
- Enhancing explainability and personalized health insights.
- Adding additional visualization and accessibility features.

## ⚠️ Medical Disclaimer

Healthora is an educational and preliminary health risk-screening tool. Its predictions are not medical diagnoses and should not replace consultation with qualified healthcare professionals.

The application is not intended for emergency use or independent medical decision-making.

## 👩‍💻 Author

**Saindhavi S**

Computer Science and Engineering Student

Chennai Institute of Technology

- GitHub: [@saindhaviselvam2008-svg](https://github.com/saindhaviselvam2008-svg)
- LinkedIn: [Saindhavi](https://www.linkedin.com/in/saindhavi24/)

---

<p align="center">
  <strong>Healthora – Making AI-powered health insights more understandable.</strong>
</p>

<p align="center">
  Built with Python, Machine Learning, Explainable AI, and curiosity. 💜
</p>
