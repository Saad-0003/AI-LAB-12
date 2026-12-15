from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

data = joblib.load("model/model.joblib")
model = data["model"]
accuracy = data["accuracy"]

@app.route("/", methods=["GET", "POST"])
def home():

    result = ""
    error = ""
    sweetness = ""
    sourness = ""
    weight = ""

    if request.method == "POST":
        try:
            sweetness = float(request.form.get("sweetness", ""))
            sourness = float(request.form.get("sourness", ""))
            weight = float(request.form.get("weight", ""))

            if (0 <= sweetness <= 10 and
                0 <= sourness <= 10 and
                50 <= weight <= 300):

                fruit = pd.DataFrame({
                    "sweetness": [sweetness],
                    "sourness": [sourness],
                    "weight_g": [weight]
                })

                result = model.predict(fruit)[0]

            else:
                error = "Enter valid values within the given ranges."

        except ValueError:
            error = "Please enter valid numbers."

    return render_template(
        "index.html",
        result=result,
        error=error,
        sweetness=sweetness,
        sourness=sourness,
        weight=weight,
        accuracy=accuracy
    )

if __name__ == "__main__":
    app.run()
