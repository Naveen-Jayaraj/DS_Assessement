from flask import Flask, render_template, request

from model_utils import FEATURES, LABELS, NUMERIC_FEATURES, get_model_bundle, predict_attrition


app = Flask(__name__)


def _coerce_form_data(form_data):
    payload = {}
    for feature in FEATURES:
        raw_value = form_data.get(feature, "").strip()
        if raw_value == "":
            raise ValueError(f"{LABELS[feature]} is required.")

        if feature in NUMERIC_FEATURES:
            payload[feature] = int(raw_value)
        else:
            payload[feature] = raw_value

    return payload


@app.route("/", methods=["GET", "POST"])
def index():
    form_values = {feature: "" for feature in FEATURES}
    selected_model = "random_forest"
    prediction = None
    probability = None
    stay_probability = None
    error = None

    try:
        bundle = get_model_bundle()
        form_options = bundle["form_options"]
        numeric_ranges = bundle["numeric_ranges"]
        model_labels = bundle["model_labels"]
    except Exception as exc:
        bundle = None
        form_options = {}
        numeric_ranges = {}
        model_labels = {}
        error = (
            "The saved models or preprocessing assets could not be loaded. "
            "Make sure the `.pt` files are inside the `models/` folder and Kaggle access is configured. "
            f"Details: {exc}"
        )

    if request.method == "POST" and bundle is not None:
        try:
            selected_model = request.form.get("model_name", "random_forest")
            form_values = _coerce_form_data(request.form)
            prediction, probability = predict_attrition(form_values, selected_model, bundle)
            if probability is not None:
                stay_probability = round(100 - probability, 2)
        except ValueError as exc:
            error = str(exc)
        except Exception as exc:
            error = f"Prediction failed: {exc}"

    return render_template(
        "index.html",
        features=FEATURES,
        labels=LABELS,
        options=form_options,
        numeric_ranges=numeric_ranges,
        model_labels=model_labels,
        selected_model=selected_model,
        form_values=form_values,
        prediction=prediction,
        probability=probability,
        stay_probability=stay_probability,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
