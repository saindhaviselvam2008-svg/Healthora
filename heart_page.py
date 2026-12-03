"""Healthora - Heart Disease Prediction page.

Uses the trained scikit-learn pipeline saved by train_models.py:
    models/heart_model.pkl  ->  Pipeline(preprocessor=ColumnTransformer, classifier=RandomForestClassifier)

Dataset: datasets/heart_cleveland_upload.csv, target "condition" (1 = heart disease present).
All 13 columns are numeric in that file (the "categorical-looking" ones are integer codes), and
train_models.py feeds them to the model as numbers - so this page does exactly the same: a coded
drop-down sends the same integer code that appears in the CSV.

The page layout, prediction flow and SHAP section live in page_common.py (shared with the CKD page).
Input is manual only.
Nothing is retrained here.
"""

from __future__ import annotations

from pathlib import Path

from page_common import DiseaseSpec, Feature, render_disease_page

BASE_DIR = Path(__file__).parent

# The CSV holds only numbers. The meaning of each code below follows the documentation published
# for this dataset version ("Heart Disease Cleveland UCI", codes counted from 0). Please check
# them against the source you downloaded the CSV from.
FEATURES = [
    Feature("age", "Age", unit="years", lo=18, hi=110, step=1, integer=True, placeholder="e.g. 54",
            plain="Heart disease becomes more common with age."),
    Feature("sex", "Sex", kind="choice", radio=True, options=((1, "Male"), (0, "Female")),
            help="The dataset records sex as male or female.",
            plain="The dataset records sex; the model has learned differences between the two groups in this sample."),
    Feature("cp", "Chest pain type", kind="choice",
            options=((0, "Typical angina"), (1, "Atypical angina"), (2, "Non-anginal pain"), (3, "No chest pain (asymptomatic)")),
            help="Stored in the dataset as codes 0-3 in this order.",
            plain="The kind of chest pain reported. The model has learned which types go with disease in its data."),
    Feature("trestbps", "Resting blood pressure", unit="mm Hg", lo=70, hi=250, step=1, integer=True,
            placeholder="e.g. 130", help="Systolic (upper) number measured at rest.",
            plain="Resting systolic blood pressure. Persistently high pressure strains the heart and arteries."),
    Feature("chol", "Serum cholesterol", unit="mg/dL", lo=80, hi=700, step=1, integer=True,
            placeholder="e.g. 240", help="Total cholesterol. If your report is in mmol/L, multiply by 38.67.",
            plain="Cholesterol in the blood; high levels can build up in artery walls."),
    Feature("fbs", "Fasting blood sugar above 120 mg/dL", kind="choice", radio=True,
            options=((0, "No"), (1, "Yes")),
            help="Yes if the fasting blood glucose was higher than 120 mg/dL (6.7 mmol/L).",
            plain="A fasting blood sugar above 120 mg/dL is a marker of raised blood sugar."),
    Feature("restecg", "Resting ECG result", kind="choice",
            options=((0, "Normal"), (1, "ST-T wave abnormality"), (2, "Left ventricular hypertrophy")),
            help="Stored in the dataset as codes 0-2 in this order.",
            plain="The resting ECG records the heart's electrical activity; abnormalities can signal strain."),
    Feature("thalach", "Maximum heart rate achieved", unit="bpm", lo=60, hi=230, step=1, integer=True,
            placeholder="e.g. 150", help="Highest heart rate reached during the exercise (stress) test.",
            plain="The peak heart rate reached in the exercise test; a lower peak can reflect reduced heart fitness."),
    Feature("exang", "Exercise-induced angina", kind="choice", radio=True,
            options=((0, "No"), (1, "Yes")),
            help="Did chest pain (angina) appear during the exercise test?",
            plain="Chest pain brought on by exercise can signal reduced blood flow to the heart."),
    Feature("oldpeak", "ST depression (exercise vs rest)", unit="mm", lo=0, hi=10, step=0.1,
            placeholder="e.g. 1.0", help="How far the ST segment of the ECG dips during exercise compared with rest.",
            plain="A bigger ST dip on the exercise ECG can signal reduced blood flow to the heart muscle."),
    Feature("slope", "Slope of the peak-exercise ST segment", kind="choice",
            options=((0, "Upsloping"), (1, "Flat"), (2, "Downsloping")),
            help="Stored in the dataset as codes 0-2 in this order.",
            plain="The shape of the ST segment on the ECG at peak exercise."),
    Feature("ca", "Major vessels coloured by fluoroscopy", kind="choice",
            options=((0, "0"), (1, "1"), (2, "2"), (3, "3")),
            help="Number of the 3 major heart vessels that show on a fluoroscopy (X-ray dye) scan.",
            plain="The number of major heart vessels highlighted on a fluoroscopy scan (0 to 3)."),
    Feature("thal", "Thallium stress test result", kind="choice",
            options=((0, "Normal"), (1, "Fixed defect"), (2, "Reversible defect")),
            help="Stored in the dataset as codes 0-2 in this order.",
            plain="A nuclear stress test of blood flow to the heart muscle."),
]

SECTIONS = [
    ("Personal details", ["age", "sex"]),
    ("Symptoms", ["cp", "exang"]),
    ("Resting tests", ["trestbps", "chol", "fbs", "restecg"]),
    ("Exercise test and imaging", ["thalach", "oldpeak", "slope", "ca", "thal"]),
]

FALLBACK_RANGE = {"age": (29.0, 77.0), "trestbps": (94.0, 200.0), "chol": (126.0, 564.0),
                  "thalach": (71.0, 202.0), "oldpeak": (0.0, 6.2)}

INTRO_CARDS = """
  <div class="dx-step"><b>THE ORGAN</b><h4>The heart</h4>
    <p>A muscular pump about the size of a fist. It beats roughly 100,000 times a day to move blood around the body.</p></div>
  <div class="dx-step"><b>THE SUPPLY</b><h4>Coronary arteries</h4>
    <p>The heart muscle is fed by its own <b>coronary arteries</b>. They must stay open so the muscle gets oxygen.</p></div>
  <div class="dx-step"><b>THE PROBLEM</b><h4>When arteries narrow</h4>
    <p>Fatty deposits can narrow these arteries and cut blood flow to the heart. This is the common form of <b>heart disease</b>.</p></div>
  <div class="dx-step"><b>THE CLUES</b><h4>What the model reads</h4>
    <p>Age and sex, chest pain, blood pressure, cholesterol and blood sugar, ECG and exercise-test results, and scan findings.</p></div>
"""


SPEC = DiseaseSpec(
    key="hd",
    name="Heart Disease",
    short="heart disease",
    emoji="❤️",
    model_paths=[BASE_DIR / "models" / "heart_model.pkl"],      # joblib.load("models/heart_model.pkl")
    dataset_path=BASE_DIR / "datasets" / "heart_cleveland_upload.csv",
    target="condition",
    target_map=None,
    features=FEATURES,
    sections=SECTIONS,
    fallback_range=FALLBACK_RANGE,
    viewer_mode="heart",
    viewer_alt="Interactive, beating 3D model of the human heart: ventricles, atria, valves and papillary muscles",
    lead="Explore your heart disease risk from a few health parameters, then see which of them drove the result.",
    intro_cards=INTRO_CARDS,
    positive_heading="Higher heart disease risk indicated",
    negative_heading="Lower heart disease risk indicated",
    positive_phrase="positive for heart disease",
    negative_phrase="negative for heart disease",
    vote_word="heart disease",
)


def render_page() -> None:
    render_disease_page(SPEC)
