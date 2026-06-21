from flask import Flask, render_template, request
import pandas as pd
import joblib
import os


# -----------------------------------
# LOAD MODEL
# -----------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
model = joblib.load(MODEL_PATH)


# -----------------------------------
# CREATE FLASK APP
# -----------------------------------
app = Flask(__name__)


# -----------------------------------
# HOME PAGE
# -----------------------------------
@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# -----------------------------------
# PREDICTION ROUTE
# -----------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    try:

        area = float(
            request.form["area"]
        )

        bedrooms = int(
            request.form["bedrooms"]
        )

        bathrooms = int(
            request.form["bathrooms"]
        )

        location = request.form["location"]

        # CREATE DATAFRAME
        data = pd.DataFrame([{

            "Area": area,

            "City": "Islamabad",

            "Bedrooms": bedrooms,

            "Bathrooms": bathrooms,

            "Location": location,

            "Property_Type": "House",

            "Servant_Quarters": 0,

            "Store_Rooms": 0,

            "Kitchens": 1,

            "Drawing_Rooms": 1
        }])

        # PREDICT
        prediction = model.predict(data)[0]

        price_pkr = round(prediction)

        price_crore = round(
            prediction / 10000000,
            2
        )

        return render_template(

            "index.html",

            prediction_text=
            f"Estimated Price: PKR {price_pkr:,}",

            crore_text=
            f"Approx Value: {price_crore} Crore PKR"
        )

    except Exception as e:

        return render_template(

            "index.html",

            prediction_text=
            f"Error: {str(e)}"
        )


# -----------------------------------
# RUN APP
# -----------------------------------
if __name__ == "__main__":

    app.run(
        debug=True
    )