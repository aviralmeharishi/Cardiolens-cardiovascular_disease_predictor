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

1. You enter height, weight, age and answers about general health, last check-up, smoking, alcohol, exercise, diet, fruit, vegetables, fried food, and conditions like diabetes, arthritis and depression.
2. BMI is worked out from height and weight.
3. The model gives a probability of heart disease. Above 50% the result is shown as higher risk.
4. Gemini writes a few suggestions for physical and mental well-being, in English and Hindi.

## 📊 Data

- **Source:** [Cardiovascular Diseases Risk Prediction Dataset](https://www.kaggle.com/datasets/alphiree/cardiovascular-diseases-risk-prediction-dataset) on Kaggle, built from the CDC's 2021 BRFSS health survey of US adults.
- **Size:** 308,854 people, 19 columns. The target is `Heart_Disease` (Yes / No).
- Column details are in [Data Description.md](Data%20Description.md).

## 🧠 The model

- **Final model:** LightGBM classifier, picked after trying Logistic Regression, Decision Tree, Random Forest and XGBoost.
- **Height, weight and BMI** are passed through a Yeo-Johnson power transform (`transformer.pkl`) to reduce skew.

| Metric | Score |
|---|---|
| Accuracy | 0.87 |
| F1 (heart disease class) | 0.49 |

**How to read these numbers:** only a small share of people in the survey have heart disease. So accuracy looks high even for a weak model, and F1 is the fairer number. An F1 of 0.49 means the model catches a fair part of the risky cases but also raises false alarms. That is one more reason this is a screening toy, not a test.

## 📁 Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `final_model.pkl` | The trained LightGBM model |
| `transformer.pkl` | Power transform for height, weight and BMI |
| `Data Description.md` | Column details |

## ▶️ Run it yourself

```bash
git clone https://github.com/aviralmeharishi/Cardiolens-cardiovascular_disease_predictor.git
cd Cardiolens-cardiovascular_disease_predictor
pip install -r requirements.txt
streamlit run app.py
```

The prediction works offline. The Gemini tips need a key in `.streamlit/secrets.toml`.

## 🔭 Ideas for next

- Raise F1 with class weights or a tuned threshold instead of the default 0.5.
- Show which answers pushed the risk up the most.

---

<div align="center">

Built by **[Aviral Meharishi](https://github.com/aviralmeharishi)** · [LinkedIn](https://www.linkedin.com/in/aviralmeharishi)

</div>
