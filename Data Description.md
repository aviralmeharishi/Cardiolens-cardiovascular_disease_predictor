# Cardiolens: Data Description

File: `Heart Disease Data.csv.gz` (read it with pandas directly, no need to unzip).
Base source: the [Cardiovascular Diseases Risk Prediction Dataset](https://www.kaggle.com/datasets/alphiree/cardiovascular-diseases-risk-prediction-dataset) on Kaggle, cleaned from the CDC's 2021 Behavioral Risk Factor Surveillance System (BRFSS) survey of US adults.

The file has **308,867 rows and 25 columns**, one row per person. After dropping `ID`, duplicate rows and two empty rows, **308,833 rows** are left, and 8.1% of them have heart disease.

## Columns

| Column | What it means | Values | Used by the model |
|---|---|---|---|
| `ID` | Row label. Not unique (308,849 distinct values in 308,867 rows) | number | No |
| `General_Health` | How the person rates their own health | Poor, Fair, Good, Very Good, Excellent | Yes |
| `Checkup` | Last routine check-up | Never, Within the past year, 2 years, 5 years, 5 or more years ago | Yes |
| `Exercise` | Any exercise in the past month | Yes / No | Yes |
| `Heart_Disease` | **Target.** Has coronary heart disease or had a heart attack | Yes / No | Target |
| `Diet_Pref` | Diet preference | Veg / Non Veg | No, see below |
| `Skin_Cancer` | Ever told they had skin cancer | Yes / No | Yes |
| `Other_Cancer` | Ever told they had another cancer | Yes / No | Yes |
| `Depression` | Ever told they had a depressive disorder | Yes / No | Yes |
| `Vaccinated` | Vaccination flag | 0 / 1 | No, see below |
| `Diabetes` | Diabetes status | No, Yes, pre-diabetes or borderline, Yes but only during pregnancy | Yes (only a clear Yes counts as 1) |
| `Arthritis` | Ever told they had arthritis | Yes / No | Yes |
| `Sex` | Sex | Male / Female | Yes |
| `Age_Category` | Age group | 13 groups, 18-24 up to 80+ | Yes, in order from 0 to 12 |
| `BP` | Blood pressure flag | 0 / 1, blank for 16,861 rows | No (the app does not ask for it) |
| `Height_(cm)` | Height | 91 to 241 cm | Yes |
| `Martial_status` | Marital status flag (the column name is spelled this way in the file) | 0 / 1 | No, see below |
| `Weight_(kg)` | Weight | 25 to 293 kg | Yes |
| `BMI` | Body mass index | 12 to 99 | Yes |
| `Smoking_History` | Ever smoked | Yes / No | Yes |
| `Blood_gp` | Blood group | A, B, O, AB, blank for 96,220 rows | No, see below |
| `Alcohol_Consumption` | Alcohol, a count per month | 0 to 30 | Yes |
| `Fruit_Consumption` | Fruit servings, a count per month | 0 to 120 | Yes |
| `Green_Vegetables_Consumption` | Green vegetable servings, a count per month | 0 to 128 | Yes |
| `Friedfood_consumption` | Fried potato servings, a count per month | 0 to 128 | Yes |

The file does not state the unit of the four consumption columns. Their ranges (alcohol never above 30) look like counts per month, which also matches the BRFSS survey.

## Problems found in this copy of the data

The Kaggle page lists 19 columns. This file has six more (`ID`, `BP`, `Blood_gp`, `Vaccinated`, `Martial_status`, `Diet_Pref`), and three of them do not hold up when checked:

| Column | What the check showed |
|---|---|
| `Blood_gp` | Blood group O has **0 heart-disease cases in 124,025 people**. Group A has 3.3%, B has 22.2%, and a missing group has 18.8%. Blood group does not work like this in real life, so a model that uses it learns the file, not medicine. Adding it lifts the model's AUC from 0.84 to 0.93, which is a warning sign, not a good result. |
| `Vaccinated` and `Martial_status` | **Identical in every row.** It is one column under two names. |
| `Diet_Pref` | Matches `Smoking_History` in 99.8% of rows (Veg means never smoked), so it adds nothing new. |

These four columns are left out of the model and the app.

## Other things to know

- Health conditions are self-reported in a phone survey, so they can be off.
- Only 8.1% of people have heart disease, so accuracy alone is a poor yardstick. The README reports AUC, precision and recall instead.
- This data is for learning, not for diagnosis.
