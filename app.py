import pickle

import pandas as pd
import streamlit as st

# "gemini-flash-latest" always points to Google's current Flash model
MODELS = ["gemini-flash-latest", "gemini-2.5-flash"]

# model.pkl is made by train_model.py. It holds the model, the column order it was
# trained on, the "higher risk" cut-off and the average heart-disease rate in the data.
with open("model.pkl", "rb") as file:
    saved = pickle.load(file)
model = saved["model"]
FEATURES = saved["features"]
CUTOFF = saved["threshold"]
AVERAGE = saved["base_rate"]

AGE_GROUPS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
              "55-59", "60-64", "65-69", "70-74", "75-79", "80+"]


def age_group(age):
    """Same 13 age groups the model was trained on, as a number from 0 to 12."""
    return 0 if age < 25 else min(1 + (age - 25) // 5, 12)


# Gemini Suggestions Function
def gemini_suggestions_via_api(higher_risk, input_features):
    prompt = f"""
    A person is in the {'higher' if higher_risk else 'lower'} risk group for cardiovascular disease.
    Based on the following lifestyle and health inputs:

    {input_features}

    Please provide clear, empathetic suggestions in English and Hindi that cover:
    - Mental well-being
    - Physical health
    - Behavioral improvement
    - Emotional support

    Tone should be calming and motivational, especially if risk is high.
    """

    # The prediction must show even if Gemini is down or the key is missing
    try:
        key = st.secrets.get("YOUR_GEMINI_API_KEY")
    except Exception:
        key = None
    if not key:
        return "AI suggestions abhi available nahi hain."
    from google import genai
    client = genai.Client(api_key=key.strip())
    for name in MODELS:
        try:
            return client.models.generate_content(model=name, contents=prompt).text
        except Exception:
            continue
    return "AI suggestions abhi available nahi hain. Thodi der baad try karo."


# Prediction Logic
def prediction(features):
    row = pd.DataFrame([features])[FEATURES]
    chance = model.predict_proba(row)[:, 1][0]
    higher = chance >= CUTOFF

    if higher:
        st.error(f"⚠️ Higher-risk group  \nEstimated chance of cardiovascular disease: **{chance:.1%}**  \n"
                 f"For comparison, about {AVERAGE:.0%} of people in the dataset have it.")
    else:
        st.success(f"✅ Lower-risk group  \nEstimated chance of cardiovascular disease: **{chance:.1%}**  \n"
                   f"For comparison, about {AVERAGE:.0%} of people in the dataset have it.")
    return higher


# Main App
def main():
    st.set_page_config(page_title="CardioLens", layout="centered")
    st.title('💓 CardioLens: Lifestyle Data Based Heart Disease Risk Predictor')
    st.caption("A learning project built on a survey dataset. It is not medical advice and not a diagnosis.")

    h = st.number_input('Enter Height (cm):', min_value=50, max_value=300, value=165, step=1)
    w = st.number_input('Enter Weight (kg):', min_value=1, max_value=300, value=65, step=1)
    bmi = w / ((h / 100) ** 2)
    age = st.slider('Tell us How old are you ? ', min_value=18, max_value=100, value=35, step=1)
    sex = (lambda x: 0 if x == 'Female' else 1)(st.selectbox('Tell Us About Your Gender ?', ['Male', "Female"]))
    gh = (lambda x: 0 if x == 'Poor' else 1 if x == 'Fair' else 2 if x == 'Good' else 3 if x == 'Very Good' else 4)(
        st.selectbox('What About Your General Health ?', ['Poor', 'Fair', 'Good', 'Very Good', 'Excellent'], index=2))
    ckup = (lambda x: 0 if x == 'Never' else 1 if x == 'Within the past year' else 2 if x == 'Within the past 2 years' else 3 if x == 'Within the past 5 years' else 4)(
        st.selectbox("When was the last time you had a check-up?", ['Never', 'Within the past year', 'Within the past 2 years', 'Within the past 5 years', '5 or more years ago'], index=1))
    smk = (lambda x: 0 if x == 'No' else 1)(st.selectbox('Do You Smoke ?', ['Yes', "No"], index=1))

    # These four are counts per month in the dataset, not 1-to-5 ratings
    st.markdown("**Eating and drinking habits** (a typical month)")
    gv = st.number_input('Green vegetable servings', min_value=0, max_value=120, value=12, step=1)
    fr = st.number_input('Fruit servings', min_value=0, max_value=120, value=30, step=1)
    fry = st.number_input('Fried food servings', min_value=0, max_value=120, value=4, step=1)
    alco = st.number_input('Days you drink alcohol', min_value=0, max_value=30, value=1, step=1)

    dep = (lambda x: 0 if x == 'No' else 1)(st.selectbox('Are You Feeling Depressed ?', ['Yes', "No"], index=1))
    exer = (lambda x: 0 if x == 'No' else 1)(st.selectbox("Do you work out every day?", ['Yes', "No"]))
    skin = (lambda x: 0 if x == 'No' else 1)(st.selectbox("Have You Ever Diagnosed With Skin Cancer ?", ['Yes', "No"], index=1))
    other = (lambda x: 0 if x == 'No' else 1)(st.selectbox("Have You Ever Diagnosed With Any Type Of Cancer?", ['Yes', "No"], index=1))
    arth = (lambda x: 0 if x == 'No' else 1)(st.selectbox("Are You Suffering from Arthritis ?", ['Yes', "No"], index=1))
    diab = (lambda x: 0 if x == 'No' else 1)(st.selectbox("Do You Have Any Type Of Diabetes?", ['Yes', "No"], index=1))

    # Named, so the order always matches the model's columns
    features = {
        "General_Health": gh, "Checkup": ckup, "Diabetes": diab, "Height_(cm)": h,
        "Weight_(kg)": w, "BMI": bmi, "Alcohol_Consumption": alco,
        "Fruit_Consumption": fr, "Green_Vegetables_Consumption": gv, "Friedfood_consumption": fry,
        "Exercise": exer, "Skin_Cancer": skin, "Other_Cancer": other,
        "Depression": dep, "Arthritis": arth, "Smoking_History": smk,
        "Sex_Male": sex, "Age_Group": age_group(age),
    }

    input_data_summary = {
        "Age group": AGE_GROUPS[age_group(age)], "Height (cm)": h, "Weight (kg)": w,
        "BMI": round(bmi, 1), "Sex": "Male" if sex else "Female", "Smoker": bool(smk),
        "Green veg servings/month": gv, "Fruit servings/month": fr,
        "Fried food servings/month": fry, "Alcohol days/month": alco, "Depressed": bool(dep),
        "Exercises daily": bool(exer), "Skin cancer": bool(skin),
        "Other cancer": bool(other), "Arthritis": bool(arth), "Diabetes": bool(diab),
        "General health (0 poor to 4 excellent)": gh, "Last check-up (0 never to 4 oldest)": ckup,
    }

    if st.button('Show Prediction'):
        higher = prediction(features)
        suggestions = gemini_suggestions_via_api(higher, input_data_summary)
        st.markdown("### 🌟 Gemini AI Suggestions")
        st.markdown(suggestions)


if __name__ == '__main__':
    main()
