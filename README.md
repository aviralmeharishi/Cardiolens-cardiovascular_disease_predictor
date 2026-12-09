<div align="center">

# 💓 Cardiolens

**Answer 17 simple questions. See how likely heart disease is for someone like you, with tips in English and Hindi.**

### 🚀 [**Open the live app**](https://cardiolens-cardiovasculardiseasepredictor-iazx9keugjtd4wjyuxbg.streamlit.app/)  ·  📄 [**Project report**](Project%20Report.pdf)

<sub>Free hosting puts the app to sleep when nobody uses it. If you see a "Zzzz" page, click the button and it is back in about a minute.</sub>

</div>

> [!IMPORTANT]
> This is a learning project, **not a medical test**. It cannot tell you whether you have heart disease. Please see a doctor for that.

> [!NOTE]
> The [project report](Project%20Report.pdf) is our original team capstone (8 members) and describes the **first version** of the model (LightGBM, accuracy 87.6%, recall 72%). Those numbers are not comparable with the scores below: that model used the broken columns and a different test split. This repo is my cleaned-up rebuild.

---

## 🤔 What is this?

A small app built on a health survey of **300,000+ US adults**. You enter your age, height, weight, health, habits and any conditions. It looks at what happened to similar people in the survey and tells you the chance, next to the average. Then Gemini writes a few well-being tips for you.

## 📉 What the survey shows

Heart disease climbs steadily with age, and people who say their own health is poor are far more likely to have it. These two things drive almost everything the app says.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/risk_by_age_health_dark.png"><img src="assets/risk_by_age_health.png" alt="Heart disease rate by age group (0.5% at 18-24 up to 22% at 80+) and by self-rated health (32% for poor, 2% for excellent)" width="850"></picture></p>

## 🧑‍🤝‍🧑 What the app tells you

Four made-up people, run through the app. The dashed line is the average person in the data.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/example_people_dark.png"><img src="assets/example_people.png" alt="Estimated chance of heart disease for four example people: 0.3%, 6.3%, 14.2% and 55.3%" width="750"></picture></p>

## ✅ Can you trust the percentages?

Yes. I split the people into 10 groups by what the app predicted, then checked how many in each group really had heart disease. Predicted and real match closely.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/calibration_dark.png"><img src="assets/calibration.png" alt="Predicted chance against the real rate for 10 groups, all close to the diagonal" width="600"></picture></p>

One honest limit: the app is **good at ranking people, not at being sure.** It catches about half of the people who have heart disease, and about 3 in 10 of the people it flags really do. That is why this is a screening toy and not a test.

## 🪤 The trap I found in the data

The file I was given had blood group, and it looked like the best clue by far. It was a trap.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/blood_group_trap_dark.png"><img src="assets/blood_group_trap.png" alt="Heart disease rate by blood group: A 3.3%, B 22.2%, O 0%, not recorded 18.8%" width="650"></picture></p>

- **Blood group O: 0 cases in 124,025 people.** Real life does not look like this.
- Using it made the model look much better (AUC 0.84 → 0.93). That is a warning sign, not a win.
- Two more columns were broken: vaccinated and marital status are the same column twice, and diet preference is a copy of smoking history.

My first version used these columns. This one does not, and the app no longer asks for them.


<details>
<summary><b>🔧 For the technical readers: model, scores, steps and files</b></summary>

<br>

**Data:** [Kaggle cardiovascular risk dataset](https://www.kaggle.com/datasets/alphiree/cardiovascular-diseases-risk-prediction-dataset) (CDC 2021 BRFSS survey). 308,833 people after cleaning, 8.1% with heart disease. Column details and the data problems are in [Data Description.md](Data%20Description.md).

**What I did**

1. Explored the data (the original notebook: charts, t-test, chi-square tests, first models).
2. Checked every column before trusting it, and removed four.
3. Turned answers into numbers: health and check-up as ordered scales, yes/no as 0/1, age as 13 ordered groups, food and drink as real monthly counts.
4. Split 80% train / 20% test (61,767 people), stratified.
5. Trained gradient boosting (`HistGradientBoostingClassifier`) and compared it with logistic regression.
6. Chose the "higher-risk" line (18%) from training data only, so the test set stayed untouched.
7. Checked calibration on the test set and built the Streamlit app.

**Scores on the test set**

| | Gradient boosting (used) | Logistic regression |
|---|---|---|
| ROC AUC | **0.835** | 0.834 |
| PR AUC | 0.307 | 0.307 |
| Precision at 18% | 0.28 | 0.28 |
| Recall at 18% | 0.53 | 0.54 |
| F1 at 18% | 0.37 | 0.37 |

A random guess scores AUC 0.5. Logistic regression does as well as boosting, so the pattern in these 18 columns is mostly simple.

**What the model leans on**

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/drivers_dark.png"><img src="assets/drivers.png" alt="Bar chart of the seven columns the model relies on most" width="600"></picture></p>

**Other fixes from the first version**

- **Scaling mismatch:** the scaler used in training was never saved, so the app fed the model different numbers than it had learned from. Tree models do not need scaling, so the new model takes raw values and this cannot come back.
- **Food and drink:** these are counts per month (fruit goes up to 120), but the notebook squeezed them into 1 to 5, with "none" and "5 or more" in the same bucket. The model now uses the real counts.
- **Age:** 13 age groups had been squeezed into 3. The model now keeps all 13.

**Files**

```
app.py                     Streamlit app
train_model.py             cleans the data, trains, prints the scores above, saves model.pkl
make_charts.py             draws the charts in assets/
model.pkl                  trained model + column order + the 18% line
Heart Disease Data.csv.gz  the data
Capstone Notebook.ipynb    original capstone notebook: EDA, hypothesis tests, first models
Project Report.pdf         the team's original final report (first version of the model)
Data Description.md        column details and the data problems
assets/                    charts (light and dark)
```

**Run it yourself**

```bash
git clone https://github.com/aviralmeharishi/Cardiolens-cardiovascular_disease_predictor.git
cd Cardiolens-cardiovascular_disease_predictor
pip install -r requirements.txt
streamlit run app.py
```

The prediction works offline. The Gemini tips need a key named `YOUR_GEMINI_API_KEY` in `.streamlit/secrets.toml`. To retrain, run `python train_model.py` (about a minute). `make_charts.py` also needs `matplotlib`.

</details>

## ⚠️ Limits

- The data is a phone survey of US adults, with self-reported answers. It says nothing about other countries, or about what *causes* heart disease.
- The file does not state the unit of the food and drink columns. They look like counts per month, so that is what the app asks for.
- The app reads patterns in the survey. It cannot tell you what would happen if you changed a habit.

---

<div align="center">

Built by **[Aviral Meharishi](https://github.com/aviralmeharishi)** · [LinkedIn](https://www.linkedin.com/in/aviralmeharishi)

</div>
