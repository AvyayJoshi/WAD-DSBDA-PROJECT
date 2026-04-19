from flask import Flask, render_template, request
import pickle
from pymongo import MongoClient
from datetime import datetime

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

# MongoDB connection
client = MongoClient("mongodb://localhost:27017/")
db = client["medical_db"]
collection = db["records"]

# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get input values safely
        data = [float(x) for x in request.form.values()]

        # Get probability
        prob = model.predict_proba([data])[0][1]

        # Decide result
        result = "High Risk" if prob > 0.5 else "Low Risk"

        # Store in MongoDB
        collection.insert_one({
            "input": data,
            "probability": float(prob),
            "result": result,
            "time": datetime.now()
        })

        return render_template(
            "result.html",
            result=result,
            prob=round(prob * 100, 2)
        )

    except Exception as e:
        return f"Error: {str(e)}"


# History route
@app.route("/history")
def history():
    records = list(collection.find().sort("time", -1))
    return render_template("history.html", records=records)


# Run app
if __name__ == "__main__":
    app.run(debug=True, use_reloader=True)