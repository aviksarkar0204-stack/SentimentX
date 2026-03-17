from flask import Flask, render_template, request, jsonify
import joblib
from src.preprocessing import preprocessing

app = Flask(__name__)

# ── Load both models once when app starts ──
svm_model = joblib.load('models/svm.pkl')
lr_model  = joblib.load('models/logistic_regression.pkl')


# ── Route 1: Serve the HTML page ──
@app.route('/')
def index():
    return render_template('index.html')


# ── Route 2: Prediction endpoint ──
@app.route('/predict', methods=['POST'])
def predict():
    # Get data sent from JavaScript fetch()
    data   = request.get_json()
    review = data.get('review', '')
    model  = data.get('model', 'svm')

    # Select the right model
    if model == 'svm':
        selected_model = svm_model
    else:
        selected_model = lr_model

    # Preprocess the raw review text
    cleaned = preprocessing(review)

    # Predict — returns 0 (negative) or 1 (positive)
    prediction  = selected_model.predict([cleaned])[0]
    is_positive = (prediction == 1)

    # Confidence scores
    if model == 'svm':
        score    = selected_model.decision_function([cleaned])[0]
        pos_prob = min(max(int((score + 2) / 4 * 100), 0), 100)
    else:
        proba    = selected_model.predict_proba([cleaned])[0]
        pos_prob = int(proba[1] * 100)

    neg_prob = 100 - pos_prob

    # Return JSON back to JavaScript
    return jsonify({
        'sentiment': 'positive' if is_positive else 'negative',
        'pos_prob' : pos_prob,
        'neg_prob' : neg_prob
    })


if __name__ == '__main__':
    app.run(debug=True)
