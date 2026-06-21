# Islamabad House Price Prediction System

A complete end-to-end Machine Learning project that scrapes real estate listings from Zameen.com, cleans and preprocesses the data, trains and compares multiple regression models, and serves predictions via an interactive Flask web application.

---

## 🚀 Features

- **Automated Web Scraping (`scripts/scraper.py`)**: Uses Selenium and BeautifulSoup to extract live property listings (price, location, size/area, bedrooms, bathrooms) in Islamabad.
- **Machine Learning Pipeline (`scripts/train.py`)**: 
  - Automatically cleans raw text data (converts "Lakh/Crore" to numerical PKR, converts "Kanal" to Marla, and parses beds/baths).
  - Preprocesses numeric and categorical fields using a `ColumnTransformer` with median imputation and One-Hot Encoding.
  - Trains and compares 5 models: **Linear Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost**.
  - Serializes the best-performing model (based on $R^2$ score) for real-time inference.
- **Interactive Web Interface (`app/app.py`)**: A Flask web application that serves a user-friendly form for predicting house prices based on user inputs (Area, Bedrooms, Bathrooms, and Location).

---

## 📁 Repository Structure

```text
├── app/
│   ├── app.py              # Flask web application server
│   ├── static/
│   │   └── style.css       # Styling for the Flask frontend
│   └── templates/
│       └── index.html      # HTML template for the web interface
├── data/
│   └── dataset.csv         # The scraped dataset containing property listings
├── models/
│   ├── best_model.pkl      # Saved Pipeline containing the best-trained model
│   └── model_results.txt   # Performance logs (MAE, MSE, RMSE, R2) for all models
├── scripts/
│   ├── scraper.py          # Selenium-based web scraper for Zameen.com
│   └── train.py            # Data cleaning, preprocessing, model training, and evaluation
├── .gitignore              # Files and folders to ignore in Git
├── README.md               # Project documentation
└── requirements.txt        # Required Python libraries
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd HousePricePredictionProject
```

### 2. Set Up Virtual Environment (Recommended)
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 How to Run

### Phase 1: Scrape Live Listings (Optional)
If you want to gather new listings or expand the current dataset, run:
```bash
python scripts/scraper.py
```
*Note: This script uses Selenium to open a browser window and collect data from Zameen.com search results, saving/updating `data/dataset.csv` incrementally.*

### Phase 2: Train and Compare Models
To run data cleaning, train the regression models, save the best-performing model pipeline, and generate the training report:
```bash
python scripts/train.py
```
This updates `models/best_model.pkl` and writes performance metrics to `models/model_results.txt`.

### Phase 3: Run the Web App
To start the Flask local server and use the web interface to make predictions:
```bash
python app/app.py
```
Once running, open your browser and navigate to:
```text
http://127.0.0.1:5000/
```

---

## 📊 Model Evaluation Summary

The models were evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and the Coefficient of Determination ($R^2$ Score) on a 20% test split. 

| Model | MAE (PKR) | RMSE (PKR) | $R^2$ Score |
| :--- | :--- | :--- | :--- |
| **Gradient Boosting** | **19,898,674** | **29,085,991** | **0.559** |
| **Random Forest** | 22,861,542 | 32,087,044 | 0.464 |
| **Linear Regression** | 24,366,235 | 33,703,899 | 0.408 |
| **XGBoost** | 20,159,292 | 33,758,556 | 0.407 |
| **Decision Tree** | 26,091,667 | 38,611,322 | 0.224 |

*Note: The best-performing model is **Gradient Boosting** with an $R^2$ score of ~0.56, which is loaded dynamically by the web app for predictions.*
