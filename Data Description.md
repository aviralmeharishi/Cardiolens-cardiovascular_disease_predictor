# Cardiolens: Data Description

Source: [Cardiovascular Diseases Risk Prediction Dataset](https://www.kaggle.com/datasets/alphiree/cardiovascular-diseases-risk-prediction-dataset) (Kaggle), cleaned from the CDC's 2021 Behavioral Risk Factor Surveillance System (BRFSS) survey.
308,854 rows, 19 columns, one row per person.

| Column | What it means | Values |
|---|---|---|
| `General_Health` | How the person rates their own health | Poor, Fair, Good, Very Good, Excellent |
| `Checkup` | Last routine check-up | Never to Within the past year |
| `Exercise` | Any exercise in the past month | Yes / No |
| `Heart_Disease` | **Target**: has coronary heart disease or had a heart attack | Yes / No |
| `Skin_Cancer` | Ever told they had skin cancer | Yes / No |
| `Other_Cancer` | Ever told they had another cancer | Yes / No |
| `Depression` | Ever told they had a depressive disorder | Yes / No |
| `Diabetes` | Diabetes status | Yes / No / borderline / during pregnancy |
| `Arthritis` | Ever told they had arthritis | Yes / No |
| `Sex` | Sex | Male / Female |
| `Age_Category` | Age group | 18-24 to 80+ |
| `Height_(cm)` | Height | cm |
| `Weight_(kg)` | Weight | kg |
| `BMI` | Body mass index | number |
| `Smoking_History` | Ever smoked | Yes / No |
| `Alcohol_Consumption` | Alcohol days in the past month | number |
| `Fruit_Consumption` | Fruit servings in the past month | number |
| `Green_Vegetables_Consumption` | Green vegetable servings in the past month | number |
| `FriedPotato_Consumption` | Fried potato servings in the past month | number |

Health conditions are self-reported in a phone survey, so they can be off. This data is for learning, not for diagnosis.
