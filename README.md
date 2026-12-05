# Fake-News-Detector
A Machine Learning Fake News Detector with a Streamlit web dashboard.

A beginner-friendly Machine Learning project that checks news headline or article is **REAL** or **FAKE** .

## Project Files Explained
* **`train.py`** — Cleans the datasets, trains 3 Machine Learning models (Logistic Regression, Decision Tree, Gradient Descent), and saves them as `.pkl` files.
* **`app.py`** — Runs the Streamlit Web Dashboard.
* **`main.py`** — Runs the Fake News Detector in the terminal.
* **`bg.jpg`** — Background image used in the web dashboard.
* **`*.pkl` files** — Pre-trained models (`vectorizer.pkl`, `logistic_model.pkl`, `tree_model.pkl`, `gradient_model.pkl`) so you can run the app directly without retraining.
* **`requirements.txt`** — List of required Python libraries.

## How to Use This Project

### 1) Download or Clone the Repository
```bash
git clone https://github.com
cd Fake-News-Detector
```
### 2) Install Required Libraries
```bash
pip install -r requirements.txt
```
### 3): Run the Web Dashboard 
*(Since `.pkl` model files are already included, you can run the app directly!)*
```bash
streamlit run app.py
```
*(Optional)* If you want to retrain the models on new CSV datasets:
```bash
python train.py
```
```bash
python train.py
```
python train.py
```
