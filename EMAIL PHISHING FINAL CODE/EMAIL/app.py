import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier
from flask import Flask, render_template, request

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

# Load the model and vectorizer from saved files
with open('model.pkl', 'rb') as file:
    rf_classifier = pickle.load(file)

with open('vectorizer.pkl', 'rb') as file:
    rf_vectorizer = pickle.load(file)

# Function to predict whether an email is phishing or not
def predict_phishing_email(subject):
    # Create a DataFrame with the email subject as a single row
    email_df = pd.DataFrame({'Subject': [subject]})

    # Use the vectorizer to transform the email subject into a feature vector
    X = rf_vectorizer.transform(email_df['Subject'])

    # Use the trained classifier to predict the probability of the email being phishing
    proba = rf_classifier.predict_proba(X)[0][1]

    # Return the probability as a percentage
    return f"{proba * 100:.2f}"  # Return only the numeric percentage

@app.route('/predict', methods=['POST', 'GET'])
def detecting_fake_news():
    if request.method == 'POST':
        subject = request.form.get('sub')
        prediction = predict_phishing_email(subject)  # Directly returns numeric percentage
        numeric_probability = float(prediction)
        trigger_alarm = numeric_probability > 25
        msg = f"The email '{subject}' has a {prediction}% chance of being phishing."
        return render_template(
            'index.html', ans='style=display:block', msg=msg, trigger_alarm=trigger_alarm
        )

if __name__ == '__main__':
    app.run(debug=True)
