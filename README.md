# Fake News Detection 

A Machine Learning web application built with **Python** and **Streamlit** that classifies news articles as **Real** or **Fake** using Natural Language Processing (NLP) and TF-IDF vectorization.

## Features
* **Text Preprocessing:** Cleans raw news text by removing special characters, punctuation, and converting text to lowercase.
* **TF-IDF Vectorization:** Converts text data into numerical features for machine learning models.
* **Multiple ML Models:** Trained and evaluated using **Logistic Regression**, **SGD Classifier**, and **Decision Tree Classifier**.
* **Interactive Web App:** User-friendly Streamlit interface (`app.py`) to test any news headline or article in real time.

##  Tech Stack
* **Language:** Python
* **Libraries:** `pandas`, `scikit-learn`, `matplotlib`, `joblib`, `streamlit`

##  Project Structure
```text
├── train.ipynb           # Model training, evaluation, and graphs (Confusion Matrix & ROC-AUC)
├── main.py               # Prediction script for testing
├── app.py                # Streamlit web application
├── model.pkl             # Saved trained ML model
├── vectorizer.pkl        # Saved TF-IDF vectorizer
├── requirements.txt      # Project dependencies
└── README.md             # Project documentation

##  How to Run Locally

1. **Clone the repository:**
   ```bash
   https://github.com/anjalisaini7296-alt/Fake-News-Detector.git
   cd your-repo-name
   ```

2. **Install required libraries:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   
## Model Evaluation
The models were evaluated using:
* **Accuracy Score & Cross-Validation**
* **Classification Report** (Precision, Recall, F1-Score)
* **Confusion Matrix & ROC-AUC Curve**
