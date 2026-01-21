from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model/house_price_model.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        input_data = pd.DataFrame([{
            "OverallQual": int(request.form["OverallQual"]),
            "GrLivArea": int(request.form["GrLivArea"]),
            "TotalBsmtSF": int(request.form["TotalBsmtSF"]),
            "GarageCars": int(request.form["GarageCars"]),
            "FullBath": int(request.form["FullBath"]),
            "Neighborhood": request.form["Neighborhood"]
        }])

        prediction = model.predict(input_data)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
