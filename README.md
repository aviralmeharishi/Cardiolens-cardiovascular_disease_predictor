<div align="center">

# 💓 Cardiolens

**Answer a few lifestyle and health questions, get an estimate of your heart disease risk and simple tips in English and Hindi.**

### 🚀 [**Open the live app**](https://cardiolens-health-predictor.streamlit.app/)

<sub>Free hosting puts the app to sleep when nobody uses it. If you see a "Zzzz" page, click the button and it is back in about a minute.</sub>

</div>

> [!IMPORTANT]
> This is a learning project, **not a medical test**. It cannot tell you whether you have heart disease. Please see a doctor for that.

---

## ❓ The problem

Heart disease often builds up for years before anyone notices. Doctors use a person's age, health, habits and history to judge who is at higher risk. This project learns the same pattern from a health survey of more than 300,000 adults, and turns it into a small app: you answer 17 questions, and it tells you roughly how likely heart disease is for someone like you, compared with the average.

## ✨ What the app does

- **Asks simple questions:** height, weight, age, sex, general health, last check-up, smoking, exercise, alcohol, fruit, vegetables and fried food, and whether you have diabetes, arthritis, depression or a past cancer.
- **Works out BMI** from your height and weight.
- **Gives an estimated chance** (for example 3.4%) and puts you in the *higher-risk* or *lower-risk* group. It always shows the average in the data (about 8%), so the number has something to be compared with.
- **Writes suggestions with Gemini** for physical and mental well-being, in English and Hindi. If Gemini is down, the prediction still shows.

## 📊 The data

- **Source:** [Cardiovascular Diseases Risk Prediction Dataset](https://www.kaggle.com/datasets/alphiree/cardiovascular-diseases-risk-prediction-dataset) on Kaggle, built from the CDC's 2021 BRFSS health survey of US adults.
- **Size:** 308,833 people after cleaning. The target is `Heart_Disease` (Yes / No), and only **8.1%** of people have it.
- Column details and data problems are in [Data Description.md](Data%20Description.md).

## 🛠️ What I did

1. **Explored the data** (the original notebook: charts, t-test and chi-square tests, first models).
2. **Checked every column** before trusting it. Four columns failed (next section) and were removed.
3. **Turned answers into numbers:** health and check-up as ordered scales, yes/no as 0/1, age as 13 ordered groups, food and drink as real monthly counts.
4. **Split** into 80% train and 20% test, keeping the 8.1% rate in both.
5. **Trained** a gradient boosting model and compared it with a plain logistic regression.
6. **Chose the "higher-risk" line (18%)** using only the training data, so the test set stayed untouched until the end.
7. **Checked that the percentages are honest** by comparing predicted and real rates on the test set.
8. **Built the Streamlit app** around the saved model.

## 🔎 Data problems found and fixed

The file has six columns that the Kaggle dataset does not list. Three of them were broken:

| Column | What the check showed |
|---|---|
| Blood group | Group **O has 0 heart-disease cases in 124,025 people**, B has 22%, a missing group has 19%. Biology does not work like this. A model that uses it jumps from AUC 0.84 to 0.93, which looks great and is wrong. |
| Vaccinated, marital status | The same values in every single row. One column under two names. |
| Diet preference | Matches smoking history in 99.8% of rows, so it adds nothing new. |

The first version of this project used blood group, and also had three more problems, all fixed now:

- **Scaling mismatch:** the scaler used in training was never saved, so the app fed the model different numbers than it had learned from. Tree models do not need scaling, so the new model takes the raw values and this cannot come back.
- **Food and drink:** these are counts per month (fruit goes up to 120), but the notebook squeezed them into 1 to 5, with "none" and "5 or more" in the same bucket. The model now uses the real counts.
- **Age:** 13 age groups had been squeezed into 3. The model now keeps all 13.

## 📈 Results

On the 61,767 people in the test set:

| | Gradient boosting (used) | Logistic regression |
|---|---|---|
| ROC AUC | **0.835** | 0.834 |
| PR AUC (stricter, for rare cases) | 0.307 | 0.307 |
| Precision at the 18% line | 0.28 | 0.28 |
| Recall at the 18% line | 0.53 | 0.54 |
| F1 at the 18% line | 0.37 | 0.37 |

**In plain words:** a random guess scores AUC 0.5, so 0.84 is a real signal. The model catches about half of the people who do have heart disease, and about 3 in 10 of the people it flags really have it. That is a lot of false alarms, which is why this is a screening toy and not a test. Logistic regression does as well as boosting, so the pattern in these 18 columns is mostly simple.

**The percentages can be trusted.** When the model says 30%, about 30% of those people really have it:

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/calibration_dark.png"><img src="assets/calibration.png" alt="Predicted chance against the real rate, in 10 groups, all close to the diagonal" width="650"></picture></p>

**What the model leans on:** age first, then how people rate their own health. Everything else adds little.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/drivers_dark.png"><img src="assets/drivers.png" alt="Bar chart of the seven columns the model relies on most" width="650"></picture></p>

## 📁 Project structure

```
app.py                     Streamlit app
train_model.py             cleans the data, trains, prints the scores above, saves model.pkl
make_charts.py             draws the two charts in assets/
model.pkl                  trained model + column order + the 18% line
Heart Disease Data.csv.gz  the data
Capstone Notebook.ipynb    original capstone notebook: EDA, hypothesis tests, first models
Data Description.md        column details and the data problems
assets/                    charts (light and dark)
```

## ▶️ Run it yourself

```bash
git clone https://github.com/aviralmeharishi/Cardiolens-cardiovascular_disease_predictor.git
cd Cardiolens-cardiovascular_disease_predictor
pip install -r requirements.txt
streamlit run app.py
```

The prediction works offline. The Gemini tips need a key named `YOUR_GEMINI_API_KEY` in `.streamlit/secrets.toml`. To retrain, run `python train_model.py` (about a minute). `make_charts.py` also needs `matplotlib`.

## ⚠️ Limits

- The data is a phone survey of US adults. Answers are self-reported, and it says nothing about people in other countries or about what *causes* heart disease.
- The file does not state the unit of the food and drink columns. They look like counts per month, so that is what the app asks for.
- The model reads patterns in the file. It cannot tell you what would happen if you changed a habit.

## 🔭 Ideas for next

- Add blood pressure (the column is in the file, but the app does not ask for it yet).
- Show which answers pushed a person's risk up the most.

---

<div align="center">

Built by **[Aviral Meharishi](https://github.com/aviralmeharishi)** · [LinkedIn](https://www.linkedin.com/in/aviralmeharishi)

</div>
