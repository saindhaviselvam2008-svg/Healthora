"""Healthora - Chronic Kidney Disease (CKD) Prediction page.

Uses the trained scikit-learn pipeline saved by train_models.py:
    models/ckd_model.pkl  ->  Pipeline(preprocessor=ColumnTransformer, classifier=RandomForestClassifier)

Dataset: datasets/kidney_disease.csv, target "classification" ("ckd" -> 1, "notckd" -> 0).
The page asks for every clinical column the model was fitted with. Which columns those are, which
are numbers and which are text categories is read from the loaded model itself, not assumed.

The page loads ONLY models/ckd_model.pkl (your retrained model, without `id`). Nothing is retrained.
Inspected at runtime from the loaded pipeline: required columns and order, which columns are numeric,
and which are text categories (with the exact categories learned).

Safety nets that only appear if the loaded file needs them:
* If the model still contains the dataset row-number `id`, the page tells the user and leaves it missing.
* If `wc` / `rc` were stored as text categories (train_models.py's 80 % "looks numeric" test is measured
  against all rows, blanks included, and these columns are only 74 % / 68 % filled), the page writes the
  number exactly as the model learned it and warns when a value is one the model never saw.

The page layout, prediction flow and SHAP section live in page_common.py (shared with the Heart page).
"""

from __future__ import annotations

from pathlib import Path

from page_common import DiseaseSpec, Feature, render_disease_page

BASE_DIR = Path(__file__).parent
YES_NO = (("no", "No"), ("yes", "Yes"))
NORMAL = (("normal", "Normal"), ("abnormal", "Abnormal"))
PRESENT = (("notpresent", "Not present"), ("present", "Present"))
DIPSTICK = tuple((float(i), "0 (none)" if i == 0 else f"{i}+") for i in range(6))
SPECIFIC_GRAVITY = tuple((v, f"{v:.3f}") for v in (1.005, 1.010, 1.015, 1.020, 1.025))

FEATURES = [
    Feature("age", "Age", unit="years", lo=1, hi=120, step=1, integer=True, placeholder="e.g. 52",
            plain="Kidney function declines with age, and chronic kidney disease becomes more common."),
    Feature("bp", "Blood pressure (diastolic)", unit="mm Hg", lo=30, hi=200, step=1, integer=True,
            placeholder="e.g. 80", help="The lower number of a blood-pressure reading such as 120/80.",
            plain="High blood pressure both damages the kidneys and is caused by kidney disease."),
    Feature("sg", "Urine specific gravity", kind="choice", options=SPECIFIC_GRAVITY,
            help="How concentrated the urine is. The dataset only contains these five values.",
            plain="Shows how concentrated urine is; damaged kidneys often cannot concentrate urine well."),
    Feature("al", "Urine albumin", kind="choice", options=DIPSTICK,
            help="Dipstick grade from 0 to 5+. The dataset only contains these six grades.",
            plain="Albumin is a protein healthy kidneys keep in the blood; protein in the urine is an early sign of kidney damage."),
    Feature("su", "Urine sugar", kind="choice", options=DIPSTICK,
            help="Dipstick grade from 0 to 5+.",
            plain="Sugar in the urine can appear when blood sugar is high, a common cause of kidney damage."),
    Feature("rbc", "Red blood cells in urine", kind="choice", radio=True, options=NORMAL,
            plain="Red cells in the urine can signal damage to the kidneys' filters."),
    Feature("pc", "Pus cells in urine", kind="choice", radio=True, options=NORMAL,
            plain="Pus cells (white blood cells) in urine suggest infection or inflammation."),
    Feature("pcc", "Pus cell clumps", kind="choice", radio=True, options=PRESENT,
            plain="Clumps of pus cells in the urine suggest infection."),
    Feature("ba", "Bacteria in urine", kind="choice", radio=True, options=PRESENT,
            plain="Bacteria in the urine suggest a urinary infection."),
    Feature("bgr", "Random blood glucose", unit="mg/dL", lo=20, hi=800, step=1, integer=True,
            placeholder="e.g. 121", help="Blood sugar measured at any time of day. If your report is in mmol/L, multiply by 18.",
            plain="High blood glucose points to diabetes, a leading cause of kidney disease."),
    Feature("bu", "Blood urea", unit="mg/dL", lo=1, hi=500, step=0.1, placeholder="e.g. 36",
            help="Blood urea, not 'BUN'. If your report is in mmol/L, multiply by 6.0.",
            plain="Urea is a waste product the kidneys clear; it builds up when they work poorly."),
    Feature("sc", "Serum creatinine", unit="mg/dL", lo=0.1, hi=100, step=0.01, placeholder="e.g. 1.2",
            help="If your report is in µmol/L, divide by 88.4.",
            plain="Creatinine is a waste product the kidneys filter; higher blood levels suggest reduced kidney function."),
    Feature("sod", "Sodium", unit="mEq/L", lo=90, hi=180, step=1, placeholder="e.g. 138",
            help="Same number as mmol/L.", plain="The kidneys help keep the body's sodium balance."),
    Feature("pot", "Potassium", unit="mEq/L", lo=1.5, hi=10, step=0.1, placeholder="e.g. 4.4",
            help="Same number as mmol/L.", plain="Failing kidneys can let potassium build up in the blood."),
    Feature("hemo", "Haemoglobin", unit="g/dL", lo=3, hi=20, step=0.1, placeholder="e.g. 13.5",
            help="If your report is in g/L, divide by 10.",
            plain="Damaged kidneys make less of the hormone that builds red blood cells, so haemoglobin often falls."),
    Feature("pcv", "Packed cell volume", unit="%", lo=10, hi=70, step=0.5, placeholder="e.g. 42",
            help="Also called haematocrit.", plain="The share of blood made up of red cells; low values go with anaemia."),
    Feature("wc", "White blood cell count", unit="cells/cumm", lo=1000, hi=60000, step=100, integer=True,
            placeholder="e.g. 7800", help="If your report says 7.8 ×10³/µL, enter 7800.",
            plain="White blood cell count reflects infection or inflammation."),
    Feature("rc", "Red blood cell count", unit="millions/cmm", lo=1.5, hi=9.5, step=0.01, placeholder="e.g. 5.2",
            plain="Red blood cell count is often lower in advanced kidney disease."),
    Feature("htn", "Hypertension", kind="choice", radio=True, options=YES_NO,
            plain="A history of high blood pressure is closely linked with kidney disease."),
    Feature("dm", "Diabetes mellitus", kind="choice", radio=True, options=YES_NO,
            plain="Diabetes is a leading cause of kidney disease."),
    Feature("cad", "Coronary artery disease", kind="choice", radio=True, options=YES_NO,
            plain="Heart and kidney disease often occur together."),
    Feature("appet", "Appetite", kind="choice", radio=True, options=(("good", "Good"), ("poor", "Poor")),
            plain="Poor appetite is common when waste products build up in the blood."),
    Feature("pe", "Pedal oedema (swollen feet)", kind="choice", radio=True, options=YES_NO,
            plain="Swollen feet can occur when the kidneys cannot remove extra fluid."),
    Feature("ane", "Anaemia", kind="choice", radio=True, options=YES_NO,
            plain="Anaemia is common in chronic kidney disease."),
]

SECTIONS = [
    ("Basic details", ["age", "bp"]),
    ("Urine tests", ["sg", "al", "su", "rbc", "pc", "pcc", "ba"]),
    ("Blood tests", ["bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"]),
    ("Medical history and symptoms", ["htn", "dm", "cad", "appet", "pe", "ane"]),
]

FALLBACK_RANGE = {"age": (2.0, 90.0), "bp": (50.0, 180.0), "bgr": (22.0, 490.0), "bu": (1.5, 391.0),
                  "sc": (0.4, 76.0), "sod": (4.5, 163.0), "pot": (2.5, 47.0), "hemo": (3.1, 17.8),
                  "pcv": (9.0, 54.0), "wc": (2200.0, 26400.0), "rc": (2.1, 8.0)}

# Model columns that are not health measurements and cannot be supplied for a real person.
IGNORED = {
    "id": ("Row ID (not a medical input)",
           "This is the dataset's row number, not a health measurement. The loaded model was trained with it, "
           "and Healthora cannot supply one for a real person, so it is left missing and the model's built-in "
           "median fill-in is used. In the training data the lower row numbers were all kidney-disease records, "
           "so this pushes the score toward CKD."),
}

INTRO_CARDS = """
  <div class="dx-step"><b>THE ORGANS</b><h4>The kidneys</h4>
    <p>Two bean-shaped organs, each about the size of a fist, below the ribcage on either side of the spine.</p></div>
  <div class="dx-step"><b>THE FILTER</b><h4>Cleaning the blood</h4>
    <p>About a million tiny filters (<b>nephrons</b>) in each kidney remove waste and extra water from the blood and turn them into urine.</p></div>
  <div class="dx-step"><b>THE PROBLEM</b><h4>When filtering fades</h4>
    <p><b>Chronic kidney disease</b> is a slow loss of this filtering over months or years, often linked to diabetes or high blood pressure. It can stay silent for a long time.</p></div>
  <div class="dx-step"><b>THE CLUES</b><h4>What the model reads</h4>
    <p>Blood tests (creatinine, urea, haemoglobin), urine tests (albumin, specific gravity), blood pressure and medical history.</p></div>
"""


# ---------------------------------------------------------------------------
# Notices about the model file (shown on the page, and again beside the result)
# ---------------------------------------------------------------------------
def _median_fill(model, column: str):
    try:
        pre = model.named_steps["preprocessor"]
        cols = [str(c) for c in pre.transformers_[0][2]]
        stats = pre.named_transformers_["numeric"].named_steps["imputer"].statistics_
        return float(stats[cols.index(column)])
    except Exception:
        return None


def extra_notes(model, schema, result, model_path: Path) -> list:
    notes = []
    if schema.ignored:                       # only if the loaded model still contains the row number
        fill = _median_fill(model, schema.ignored[0])
        fill_text = f" (about {fill:.0f})" if fill is not None else ""
        if result is None:
            notes.append(
                '<div class="dx-note dx-warn dx-id"><b>Notice about this model file.</b> '
                f'<code>models/{model_path.name}</code> still uses the dataset row number <code>id</code> as an input. '
                'In <code>kidney_disease.csv</code> rows 0-249 are all CKD and 250-399 all not-CKD, so the model can use it '
                'as a shortcut. A real person has no such number: Healthora leaves it missing and the model\'s own median '
                f'fill-in{fill_text} is used, which sits on the CKD side. Expect <b>CKD scores higher than the clinical '
                'inputs justify</b>; the reliability box after a prediction measures the effect.</div>')
        else:
            notes.append('<div class="dx-note dx-warn dx-id">⚠️ <b>Model caveat:</b> this model file still uses the '
                         'dataset row number <code>id</code> (left missing here), so the score can be inflated toward CKD.</div>')
    as_text = [c for c in ("wc", "rc") if c in schema.categorical]
    if as_text and result is None:
        names = " and ".join({"wc": "white cell count", "rc": "red cell count"}[c] for c in as_text)
        notes.append(
            f'<div class="dx-note dx-warn">⚠️ <b>Text-labelled inputs.</b> This model file stores the {names} as text '
            'labels (one label per exact value seen in training), not as numbers. Healthora writes your number '
            'exactly the way the model learned it. A value the model never saw is ignored by it, and you will be '
            'warned when that happens.</div>')
    return notes


SPEC = DiseaseSpec(
    key="ck",
    name="Chronic Kidney Disease",
    short="chronic kidney disease",
    emoji="🫘",
    model_paths=[BASE_DIR / "models" / "ckd_model.pkl"],      # joblib.load("models/ckd_model.pkl")
    dataset_path=BASE_DIR / "datasets" / "kidney_disease.csv",
    target="classification",
    target_map={"ckd": 1, "notckd": 0, "not ckd": 0},
    features=FEATURES,
    sections=SECTIONS,
    fallback_range=FALLBACK_RANGE,
    viewer_mode="kidney",
    viewer_alt="Interactive 3D model of both kidneys with ureters and adrenal glands",
    lead="Explore chronic kidney disease risk from blood tests, urine tests and medical history, then see which of them drove the result.",
    intro_cards=INTRO_CARDS,
    ignored=IGNORED,
    extra_notes=extra_notes,
    positive_heading="Chronic kidney disease indicated",
    negative_heading="Chronic kidney disease not indicated",
    positive_phrase="positive for chronic kidney disease",
    negative_phrase="negative for chronic kidney disease",
    vote_word="CKD",
)


def render_page() -> None:
    render_disease_page(SPEC)
