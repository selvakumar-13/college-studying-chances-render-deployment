from flask import Flask, request, render_template
import pickle
import numpy as np

# Load model
model_path = 'model.pkl'
with open(model_path, 'rb') as file:
    model = pickle.load(file)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect features from form (all values are strings, convert to float)
        int_features = [float(x) for x in request.form.values()]
        final_features = [np.array(int_features)]

        # Prediction
        prediction = model.predict(final_features)
        output = "Will go to college" if prediction[0] == 1 else "Will not go to college"

        return render_template('index.html', prediction_text=f'Prediction: {output}')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {e}')

if __name__ == "__main__":
    app.run(debug=True)
