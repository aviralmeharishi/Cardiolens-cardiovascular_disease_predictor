<div align="center">

# 💓 Cardiolens

**Answer a few lifestyle and health questions, get an estimate of your heart disease risk and simple tips in English and Hindi.**

### 🚀 [**Open the live app**](https://cardiolens-health-predictor.streamlit.app/)

<sub>Free hosting puts the app to sleep when nobody uses it. If you see a "Zzzz" page, click the button and it is back in about a minute.</sub>

</div>

> [!IMPORTANT]
> This is a learning project, **not a medical test**. It cannot tell you whether you have heart disease. Please see a doctor for that.

---

## 🧪 What the app does

1. You enter height, weight, age and answers about general health, last check-up, smoking, alcohol, exercise, fruit, vegetables, fried food, and conditions like diabetes, arthritis and depression.
2. BMI is worked out from height and weight.
3. The model gives an estimated chance of heart disease and says whether you fall in the higher-risk or lower-risk group. It also shows the average in the data (about 8%), so a number like 3% or 25% means something.
4. Gemini writes a few suggestions for physical and mental well-being, in English and Hindi.

## 📊 Data

- **Source:** [Cardiovascular Diseases Risk Prediction Dataset](https://www.kaggle.com/datasets/alphiree/cardiovascular-diseases-risk-prediction-dataset) on Kaggle, built from the CDC's 2021 BRFSS health survey of US adults.
- **Size:** 308,833 people after cleaning. The target is `Heart_Disease` (Yes / No), and only **8.1%** of people have it.
- Column details are in [Data Description.md](Data%20Description.md).

## 🔎 A data problem I found, and fixed

The file I was given has six columns that the Kaggle dataset does not list, and three of them were broken:

| Column | What the check showed |
|---|---|
| Blood group | Group **O has 0 heart-disease cases in 124,025 people**, B has 22%, and a missing group has 19%. That is not how biology works. Adding it pushes AUC from 0.84 to 0.93, which looks great and is wrong. |
| Vaccinated and marital status | The same values in every single row. One column under two names. |
| Diet preference | Matches smoking history in 99.8% of rows. |

My first version of this project used blood group as an input, so part of what it "knew" came from a quirk in the file. The model now leaves these four columns out, and the app no longer asks for them.

Other fixes from the first version:

- **Scaling mismatch.** The notebook scaled height, weight and BMI, but the scaler was never saved, so the app fed the model different numbers than it was trained on. Tree models do not need scaling, so the new model takes the raw values and the problem cannot come back.
- **Food and drink columns.** They are counts per month (fruit goes up to 120), but the notebook squeezed them into 1 to 5, with "none" and "5 or more" landing in the same bucket. The model now uses the real counts, and the app asks for them.
- **Age.** 13 age groups had been squeezed into 3. The model now keeps all 13.

## 🧠 The model

- **Model:** gradient boosting (`HistGradientBoostingClassifier` from scikit-learn), compared against a plain logistic regression.
- **Split:** 80% train, 20% test (61,767 people), stratified, so both parts keep the 8.1% rate.
- **Cut-off:** the "higher risk" line is 18%. It was chosen on the training data only (5-fold predictions), so the test set was not used to tune it.

| On the held-out test set | Gradient boosting | Logistic regression |
|---|---|---|
| ROC AUC | 0.835 | 0.834 |
| PR AUC (a stricter score for rare cases) | 0.307 | 0.307 |
| Precision at the 18% cut-off | 0.28 | 0.28 |
| Recall at the 18% cut-off | 0.53 | 0.54 |
| F1 at the 18% cut-off | 0.37 | 0.37 |

**How to read these numbers:** a random guess scores AUC 0.5, so 0.84 is a real signal. At the cut-off, the model catches about half of the people who do have heart disease, and about 3 in 10 people it flags actually have it. That is a lot of false alarms, which is one more reason this is a screening toy and not a test. Logistic regression does as well as boosting, which tells me the signal in these 18 columns is mostly simple and additive.

**Are the percentages honest?** Yes. Grouping the test set by predicted chance, the predicted and actual rates line up:

| Predicted chance | Actual rate | People |
|---|---|---|
| under 1% | 0.4% | 15,883 |
| 1% to 5% | 2.5% | 19,748 |
| 5% to 18% | 10.6% | 16,814 |
| 18% to 40% | 25.8% | 8,232 |
| 40% to 60% | 47.6% | 1,077 |
| 60% and above | too few people to judge | 13 |

**What the model leans on most** (how much AUC drops when a column is shuffled): age (0.13), general health (0.06), sex (0.02), then diabetes, smoking, arthritis and check-up (under 0.01 each). Age and self-rated health do most of the work.

## 📁 Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `train_model.py` | Cleans the data, trains the model, prints the scores above and saves `model.pkl` |
| `model.pkl` | The trained model, its column order and the 18% cut-off |
| `Heart Disease Data.csv.gz` | The data |
| `Capstone Notebook.ipynb` | My original capstone notebook: EDA, hypothesis tests and a first set of models. The app now uses `train_model.py`, which fixes the problems listed above |
| `Data Description.md` | Column details and the data problems |

## ▶️ Run it yourself

```bash
git clone https://github.com/aviralmeharishi/Cardiolens-cardiovascular_disease_predictor.git
cd Cardiolens-cardiovascular_disease_predictor
pip install -r requirements.txt
streamlit run app.py
```

The prediction works offline. The Gemini tips need a key named `YOUR_GEMINI_API_KEY` in `.streamlit/secrets.toml`. To retrain, run `python train_model.py` (about a minute).

## ⚠️ Limits

- The data is a phone survey of US adults. Answers are self-reported, and it says nothing about people in other countries or about what causes heart disease.
- The unit of the food and drink columns is not stated in the file. They look like counts per month, so that is what the app asks for.
- The model reads patterns in the file. It cannot tell you what would happen if you changed a habit.

## 🔭 Ideas for next

- Add blood pressure (the column is in the file, but the app does not ask for it yet).
- Show which answers pushed a person's risk up the most.

---

<div align="center">

Built by **[Aviral Meharishi](https://github.com/aviralmeharishi)** · [LinkedIn](https://www.linkedin.com/in/aviralmeharishi)

</div>
