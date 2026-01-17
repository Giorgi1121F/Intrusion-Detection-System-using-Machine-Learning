# Intrusion Detection System using Machine Learning (Web/HTTP IDS)

## Project Overview
This project implements a **Web-based Intrusion Detection System (IDS)** using **Machine Learning in Python**.  
The system analyzes **HTTP requests / URLs** and classifies them as:

- **normal** – benign web traffic  
- **attack** – malicious requests (SQL Injection, XSS, Path Traversal, Command Injection)

The goal is to demonstrate how ML techniques can be applied to intrusion detection at the application (HTTP) layer.

---

## Features
- URL & HTTP request analysis
- Hand-crafted security features (keywords, entropy, encoding patterns)
- TF-IDF text vectorization
- Logistic Regression classifier
- Model evaluation with Precision, Recall, F1-score, Confusion Matrix
- CLI-based training and prediction

---

## Project Structure
```
PROJECT/
│
├── code.py              # Main IDS ML implementation
├── web_ids_50.csv       # Training dataset (50 samples)
├── new_requests.csv     # New HTTP requests for prediction
├── web_ids.pkl          # Trained ML model (generated)
├── predictions.csv      # Prediction output (generated)
└── README.md            # Project documentation
```

---

## Requirements
- Python 3.9+
- Required libraries:
```
pip install pandas scikit-learn joblib
```

---

## Dataset
**web_ids_50.csv** contains:
- `url`   – HTTP request / URL
- `label` – `normal` or `attack`

Example:
```csv
url,label
/index.php?id=1,normal
/index.php?id=1 OR 1=1,attack
```

---

## Training the Model
Run the following command to train the IDS model:

```
python code.py train --data web_ids_50.csv --label_col label --text_col url --out web_ids.pkl
```

Output:
- Classification Report
- Confusion Matrix
- Saved model: `web_ids.pkl`

---

## Making Predictions
Prepare a CSV file (`new_requests.csv`) with the following format:

```csv
url
/index.php?id=5
/search?q=hello
/page.php?file=../../etc/passwd
```

Run prediction:
```
python code.py predict --model web_ids.pkl --data new_requests.csv --out predictions.csv
```

The output file `predictions.csv` will include:
- `prediction`
- `prediction_confidence`

---

## Evaluation
Evaluate the trained model on a labeled dataset:

```
python code.py eval --model web_ids.pkl --data web_ids_50.csv --label_col label --text_col url
```

---

## Machine Learning Approach
- **Text Features**: TF-IDF (1–3 grams)
- **Security Features**:
  - Keyword detection
  - SQLi / XSS patterns
  - URL length and structure
  - Percent encoding
  - Shannon entropy
- **Model**: Logistic Regression (balanced classes)

---

## Academic Value
This project demonstrates:
- Practical IDS design
- Feature engineering for cybersecurity
- Supervised ML classification
- Model evaluation and interpretation

Suitable for:
- Cybersecurity coursework
- Machine Learning assignments
- IDS / SOC demonstrations

---

## Author
Intrusion Detection System using Machine Learning  
Developed for academic purposes.
