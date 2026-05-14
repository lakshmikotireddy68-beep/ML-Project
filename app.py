from flask import Flask, render_template, request
from id3 import decision_tree, predict

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def prediction():
    sample = {
        "CGPA": request.form['CGPA'],
        "Communication_Skills": request.form['Communication_Skills'],
        "Aptitude_Score": request.form['Aptitude_Score'],
        "Technical_Skills": request.form['Technical_Skills'],
        "Internship_Experience": request.form['Internship_Experience'],
        "Projects_Completed": request.form['Projects_Completed']
    }

    result = predict(decision_tree, sample)

    return render_template(
        'index.html',
        prediction_text="Placement Prediction: " + result
    )

if __name__ == "__main__":
    app.run(debug=True)