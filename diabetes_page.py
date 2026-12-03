"""Healthora - Diabetes Prediction page.

Uses the trained scikit-learn pipeline saved by train_models.py:
    models/diabetes_model.pkl  ->  Pipeline(preprocessor=ColumnTransformer, classifier=RandomForestClassifier)

Nothing is retrained here. The page only loads that file with joblib and calls
`predict` / `predict_proba`; SHAP values are computed from that same model.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from anatomy_viewer import render_viewer

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "diabetes_model.pkl"        # joblib.load("models/diabetes_model.pkl")
DATASET_PATH = BASE_DIR / "datasets" / "diabetes_prediction_dataset.csv"
TARGET = "diabetes"

DISCLAIMER = ("Healthora provides educational and preliminary health risk screening only. "
              "It is not a medical diagnosis. Consult a qualified healthcare professional "
              "for medical advice.")

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------
# The *required columns* always come from the loaded model (`feature_names_in_`).
# This table only adds labels, units, entry limits and plain-language descriptions
# for the columns that exist in diabetes_prediction_dataset.csv.
EXPECTED_FEATURES = {
    "gender", "age", "hypertension", "heart_disease",
    "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level",
}
LABELS = {
    "age": "Age", "gender": "Gender", "bmi": "BMI", "hypertension": "Hypertension",
    "heart_disease": "Heart disease", "smoking_history": "Smoking history",
    "HbA1c_level": "HbA1c level", "blood_glucose_level": "Blood glucose level",
}
UNITS = {"age": "years", "bmi": "kg/m²", "HbA1c_level": "%", "blood_glucose_level": "mg/dL"}
# Hard limits for what the input boxes accept (physiologically plausible values).
HARD_LIMITS = {"age": (1.0, 120.0), "bmi": (10.0, 100.0),
               "HbA1c_level": (3.0, 15.0), "blood_glucose_level": (20, 800)}
# Range actually present in diabetes_prediction_dataset.csv (read from the file when available;
# these are the values of the supplied dataset and are only the fallback).
FALLBACK_TRAIN_RANGE = {"age": (0.08, 80.0), "bmi": (10.01, 95.69),
                        "HbA1c_level": (3.5, 9.0), "blood_glucose_level": (80, 300)}
SMOKING_HELP = {
    "never": "Never smoked", "former": "Used to smoke, quit", "current": "Currently smokes",
    "not current": "Not a current smoker", "ever": "Has smoked at some point",
    "No Info": "No smoking information",
}
PLAIN = {
    "age": "Diabetes becomes more common with age.",
    "gender": "The dataset records gender; the model has learned small differences between groups.",
    "bmi": "Body-mass index relates weight to height. Higher values are linked to insulin resistance.",
    "hypertension": "High blood pressure often occurs together with diabetes.",
    "heart_disease": "Heart disease and diabetes share many risk factors.",
    "smoking_history": "Smoking is associated with higher diabetes risk.",
    "HbA1c_level": "HbA1c is the average blood sugar over roughly 2-3 months. It is the strongest clue here.",
    "blood_glucose_level": "The amount of sugar in the blood at the time of the test.",
}


@dataclass
class Schema:
    columns: list[str]                       # exact order the model was fitted with
    numeric: list[str]
    categorical: dict[str, list[str]]        # column -> categories seen in training
    problems: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Model, schema, training range
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained diabetes model…")
def load_model():
    return joblib.load(MODEL_PATH)


def read_schema(model) -> Schema:
    """Read the required inputs from the fitted pipeline itself - nothing is assumed."""
    pre = model.named_steps["preprocessor"]
    columns = [str(c) for c in model.feature_names_in_]
    numeric, categorical = [], {}
    for name, transformer, cols in pre.transformers_:
        if name == "remainder":
            continue
        cols = [str(c) for c in cols]
        if name == "numeric":
            numeric = cols
        elif name == "categorical":
            encoder = transformer.named_steps["encoder"]
            categorical = {c: [str(v) for v in cats] for c, cats in zip(cols, encoder.categories_)}
    problems = []
    if set(columns) != EXPECTED_FEATURES:
        problems.append(
            "The loaded model expects different columns than diabetes_prediction_dataset.csv "
            f"({sorted(set(columns) ^ EXPECTED_FEATURES)}). Please check models/diabetes_model.pkl.")
    return Schema(columns, numeric, categorical, problems)


@st.cache_data(show_spinner=False)
def train_range() -> dict:
    if DATASET_PATH.is_file():
        try:
            data = pd.read_csv(DATASET_PATH, usecols=list(FALLBACK_TRAIN_RANGE))
            return {c: (float(data[c].min()), float(data[c].max())) for c in FALLBACK_TRAIN_RANGE}
        except Exception:
            pass
    return dict(FALLBACK_TRAIN_RANGE)


def positive_index(model) -> int:
    return [int(c) for c in model.classes_].index(1)


def predict(model, schema: Schema, values: dict) -> dict:
    """One-row DataFrame in the exact training column order -> the pipeline's own prediction."""
    row = pd.DataFrame([{c: values[c] for c in schema.columns}], columns=schema.columns)
    for col in ("hypertension", "heart_disease", "blood_glucose_level"):
        if col in row:
            row[col] = row[col].astype("int64")        # same dtypes the model was trained on
    for col in ("age", "bmi", "HbA1c_level"):
        if col in row:
            row[col] = row[col].astype("float64")
    proba = float(model.predict_proba(row)[0][positive_index(model)])
    label = int(model.predict(row)[0])
    return {"row": row, "label": label, "probability": proba}


# ---------------------------------------------------------------------------
# Held-out check of the probability (reproduces the split used in train_models.py)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Checking the model on held-out data…")
def heldout_summary(_model, modified: float):
    """Reproduce train_models.py's 80/20 split (random_state=42, stratify) to see how the model's
    probability behaved on records it never saw during training."""
    from sklearn.model_selection import train_test_split

    data = pd.read_csv(DATASET_PATH)
    data.columns = data.columns.str.strip()
    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].str.strip()
    data = data.dropna(subset=[TARGET])
    X, y = data.drop(columns=[TARGET]), pd.to_numeric(data[TARGET])
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    proba = _model.predict_proba(X_test[list(_model.feature_names_in_)])[:, positive_index(_model)]
    pred = (proba >= 0.5).astype(int)
    tp = int(((pred == 1) & (y_test.values == 1)).sum())
    summary = {
        "n": int(len(y_test)),
        "accuracy": float((pred == y_test.values).mean()),
        "recall": tp / max(1, int((y_test.values == 1).sum())),
        "precision": tp / max(1, int((pred == 1).sum())),
        "prevalence": float(y_test.mean()),
    }
    edges = np.round(np.linspace(0, 1, 11), 2)
    bins = pd.cut(proba, edges, include_lowest=True)
    table = (pd.DataFrame({"bin": bins, "y": y_test.values})
             .groupby("bin", observed=False)["y"].agg(["count", "mean"]).reset_index())
    table["range"] = [f"{int(i.left * 100)}-{int(i.right * 100)}%" for i in table["bin"]]
    return summary, table[["range", "count", "mean"]]


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Preparing the SHAP explainer…")
def get_explainer(_model, version: float):
    import shap
    return shap.TreeExplainer(_model.named_steps["classifier"])


def original_feature(transformed_name: str, columns: list[str]) -> str:
    """'categorical__smoking_history_never' -> 'smoking_history'; 'numeric__bmi' -> 'bmi'."""
    base = transformed_name.split("__", 1)[-1]
    for col in sorted(columns, key=len, reverse=True):
        if base == col or base.startswith(col + "_"):
            return col
    return base


def explain(model, schema: Schema, row: pd.DataFrame) -> dict:
    """Real SHAP values for this one row, summed back onto the user's original inputs."""
    pre = model.named_steps["preprocessor"]
    explainer = get_explainer(model, MODEL_PATH.stat().st_mtime)
    x = pre.transform(row)
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    names = [str(n) for n in pre.get_feature_names_out()]
    raw = explainer.shap_values(x, check_additivity=False)
    pos = positive_index(model)
    if isinstance(raw, list):
        values = np.asarray(raw[pos])[0]
    else:
        raw = np.asarray(raw)
        values = raw[0, :, pos] if raw.ndim == 3 else raw[0]
    expected = np.atleast_1d(explainer.expected_value)
    base = float(expected[pos] if expected.size > 1 else expected[0])

    grouped = {c: 0.0 for c in schema.columns}
    for name, value in zip(names, values):
        grouped[original_feature(name, schema.columns)] += float(value)
    return {"grouped": grouped, "base": base, "encoded_names": names, "encoded_values": values}


def describe_value(col: str, value) -> str:
    if col in ("hypertension", "heart_disease"):
        return "Yes" if int(value) == 1 else "No"
    if col in UNITS and col != "age":
        return f"{value:g} {UNITS[col]}"
    if col == "age":
        return f"{value:g} years"
    return str(value)


def shap_figure(result: dict, row: pd.DataFrame, schema: Schema):
    import matplotlib.pyplot as plt
    import shap

    cols = schema.columns
    explanation = shap.Explanation(
        values=np.array([result["grouped"][c] for c in cols]),
        base_values=result["base"],
        data=np.array([describe_value(c, row.iloc[0][c]) for c in cols], dtype=object),
        feature_names=[LABELS.get(c, c) for c in cols],
    )
    plt.close("all")
    shap.plots.waterfall(explanation, max_display=len(cols), show=False)
    fig = plt.gcf()
    fig.set_size_inches(8.2, 4.6)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(values: dict, schema: Schema) -> tuple[list[str], list[str]]:
    """Return (blocking problems, soft warnings). Predict only when there are no problems."""
    problems, warnings = [], []
    ranges = train_range()
    for col in schema.columns:
        value = values.get(col)
        label = LABELS.get(col, col)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            problems.append(f"{label} is missing")
            continue
        if col in HARD_LIMITS:
            lo, hi = HARD_LIMITS[col]
            if not lo <= value <= hi:
                problems.append(f"{label} must be between {lo:g} and {hi:g} {UNITS.get(col, '')}".strip())
                continue
            tlo, thi = ranges[col]
            if not tlo <= value <= thi:
                warnings.append(f"{label} ({value:g}) is outside the range in the training data "
                                f"({tlo:g}-{thi:g}); the model has not seen values like this, so treat the "
                                f"result with extra caution.")
        if col in schema.categorical and str(value) not in schema.categorical[col]:
            problems.append(f"{label} '{value}' is not a category the model knows")
    return problems, warnings


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
PAGE_EXTRA_CSS = """
<style>
.dx-hero h1{margin:0; font-size:2.3rem; font-weight:800;}
.dx-hero p.lead{margin:.3rem 0 0; color:var(--blue); font-size:1.05rem; font-weight:500;}
.dx-visual-wrap{margin-top:1rem;}
.dx-steps{display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:1rem; margin-top:1.1rem;}
.dx-step{background:#fff; border:1px solid #E3E6FA; border-radius:18px; padding:1.05rem 1.1rem;
  box-shadow:0 8px 22px rgba(102,136,204,.09);}
.dx-step > b:first-child{display:block; font-size:.78rem; color:var(--violet); margin-bottom:.25rem;}
.dx-step h4{margin:0 0 .25rem; font-size:1rem; padding:0;}
.dx-step p{margin:0; font-size:.88rem; line-height:1.5; color:var(--muted);}
.dx-badge{display:inline-block; padding:.28rem .7rem; border-radius:99px; font-size:.76rem; font-weight:700;}
.dx-ok{color:#14715B; background:#DDF5EC;} .dx-miss{color:#9A3412; background:#FFEDD5;}
.dx-info{color:#3B4FA3; background:#E3E8FF;}
.dx-fieldrow{display:flex; flex-wrap:wrap; gap:.5rem; margin:.4rem 0 .8rem;}
.dx-note{padding:.8rem 1rem; border-radius:14px; background:#fff; border:1px solid #D4D9FA;
  font-size:.88rem; line-height:1.55; color:var(--text); margin:.4rem 0;}
.dx-warn{border-left:5px solid #F59E0B; background:#FFFBEB;}
.dx-bad{border-left:5px solid #E4687A; background:#FFF1F3;}
.dx-result{border-radius:24px; padding:1.6rem 1.7rem; background:#fff; border:1px solid #E1E4FB;
  box-shadow:0 14px 34px rgba(102,136,204,.16); border-top:7px solid var(--accent);}
.dx-result .tag{font-size:.78rem; font-weight:800; letter-spacing:.06em; text-transform:uppercase;
  color:var(--accent);}
.dx-result h2{margin:.25rem 0 .2rem; font-size:1.75rem; padding:0;}
.dx-result .sub{margin:0; color:var(--muted); font-size:.95rem;}
.dx-prob{display:flex; align-items:baseline; gap:.6rem; margin-top:1.1rem;}
.dx-prob strong{font-size:2.8rem; line-height:1; color:var(--accent);}
.dx-prob span{color:var(--muted); font-size:.9rem;}
.dx-bar{position:relative; height:14px; border-radius:99px; margin:.9rem 0 .35rem;
  background:linear-gradient(90deg,#CFEFE3,#FDE9B5 55%,#F9C0C8);}
.dx-bar i{position:absolute; top:-5px; width:6px; height:24px; border-radius:4px; background:var(--text);
  transform:translateX(-3px);}
.dx-bar u{position:absolute; top:-3px; height:20px; border-left:2px dashed rgba(52,69,99,.55);}
.dx-scale{display:flex; justify-content:space-between; font-size:.74rem; color:var(--muted);}
.dx-inputs{display:flex; flex-wrap:wrap; gap:.4rem; margin-top:1rem;}
.dx-inputs span{padding:.25rem .65rem; border-radius:99px; background:var(--lav); font-size:.8rem;
  font-weight:600; color:#4B3A8F;}
.dx-driver{display:flex; gap:.8rem; align-items:flex-start; padding:.8rem .95rem; border-radius:14px;
  background:#fff; border:1px solid #E3E6FA; margin:.45rem 0;}
.dx-driver .amt{min-width:78px; font-weight:800; font-size:1rem;}
.dx-up .amt{color:#D1344F;} .dx-down .amt{color:#2563EB;}
.dx-driver p{margin:0; font-size:.9rem; line-height:1.5;}
.dx-driver small{color:var(--muted);}
/* The dashboard defines a generic .icon box; keep Streamlit's own SVG icons small. */
svg.icon{width:16px !important; height:16px !important; border-radius:0 !important;
  background:none !important; display:inline-block !important;}
[data-testid="stMainBlockContainer"] button[kind="primary"] p{color:#fff;}
[data-testid="stMainBlockContainer"] button[kind="primary"]{
  background:linear-gradient(100deg,var(--blue),var(--violet)); border:none; color:#fff;
  border-radius:13px; font-weight:700; box-shadow:0 10px 22px rgba(139,92,246,.25);}
[data-testid="stMainBlockContainer"] button[kind="primary"]:disabled{opacity:.45; box-shadow:none;}
@media (max-width:1000px){ .dx-steps{grid-template-columns:repeat(2,minmax(0,1fr));} }
@media (max-width:600px){ .dx-steps{grid-template-columns:1fr;} }
</style>
"""


def esc(value) -> str:
    return html.escape(str(value))


# ---------------------------------------------------------------------------
# Input widgets (Manual Input)
# ---------------------------------------------------------------------------
def input_fields(prefix: str, schema: Schema, marks: dict | None = None) -> dict:
    """Draw the model's input fields. Empty fields stay empty: nothing is pre-filled or guessed."""
    marks = marks or {}
    values: dict = {}
    layout = (("age", "gender", "bmi"),
              ("HbA1c_level", "blood_glucose_level", "smoking_history"),
              ("hypertension", "heart_disease"))
    slots = {}
    for row_cols in layout:
        row = st.columns(3, gap="medium")
        for col, slot in zip(row_cols, row):
            slots[col] = slot

    def mark(col):
        if col in marks:
            st.caption(("✅ " if marks[col] == "found in report" else "⚠️ ") + marks[col].capitalize())

    for col in schema.columns:
        key, label = f"{prefix}_{col}", LABELS.get(col, col)
        with slots.get(col, st.container()):
            if col == "age":
                values[col] = st.number_input(f"Age (years)", 1.0, 120.0, value=None,
                                              step=1.0, format="%.0f", key=key, placeholder="e.g. 45")
            elif col == "bmi":
                values[col] = st.number_input(f"BMI (kg/m²)", 10.0, 100.0, value=None,
                                              step=0.1, format="%.1f", key=key, placeholder="e.g. 26.5")
            elif col == "HbA1c_level":
                values[col] = st.number_input(f"HbA1c (%)", 3.0, 15.0, value=None,
                                              step=0.1, format="%.1f", key=key, placeholder="e.g. 5.7",
                                              help="Glycated haemoglobin, in %. If your report is in "
                                                   "mmol/mol: % = mmol/mol ÷ 10.929 + 2.15")
            elif col == "blood_glucose_level":
                values[col] = st.number_input(f"Blood glucose (mg/dL)", 20, 800, value=None,
                                              step=1, key=key, placeholder="e.g. 110",
                                              help="In mg/dL. If your report is in mmol/L, multiply by 18.")
            elif col == "gender":
                values[col] = st.selectbox(f"Gender", schema.categorical[col], index=None,
                                           key=key, placeholder="Select")
            elif col == "smoking_history":
                options = schema.categorical[col]
                values[col] = st.selectbox(
                    f"Smoking history", options, index=None, key=key, placeholder="Select",
                    format_func=lambda v: f"{v} — {SMOKING_HELP.get(v, '')}" if v in SMOKING_HELP else v)
            elif col in ("hypertension", "heart_disease"):
                choice = st.radio(f"{label}", ["No", "Yes"], index=None, horizontal=True, key=key)
                values[col] = None if choice is None else (1 if choice == "Yes" else 0)
            mark(col)
    return values


def notes_block(problems: list[str], warnings: list[str], show_missing: bool = True) -> None:
    if warnings:
        st.html("".join(f'<div class="dx-note dx-warn">⚠️ {esc(w)}</div>' for w in warnings))
    if problems and show_missing:
        items = "".join(f"<li>{esc(p)}</li>" for p in problems)
        st.html(f'<div class="dx-note dx-bad"><b>Needed before prediction:</b><ul style="margin:.3rem 0 0 1.1rem">{items}</ul></div>')


def run_prediction(model, schema, values, source: str) -> None:
    result = predict(model, schema, values)
    st.session_state["dx_result"] = {**result, "source": source, "values": dict(values)}
    st.session_state["dx_shap"] = False


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def render_intro() -> None:
    st.html(PAGE_EXTRA_CSS)
    st.html('<div class="dx-hero"><h1>Diabetes Risk Prediction 🩸</h1>'
            '<p class="lead">Explore your diabetes risk from a few health parameters, then see '
            'which of them drove the result.</p></div><div class="divider"></div>')
    render_viewer("pancreas", "", "", 520,
                  "Interactive 3D model of the pancreas, highlighted in gold among faded nearby organs")
    st.html("""
    <div class="dx-steps">
      <div class="dx-step"><b>THE ORGAN</b><h4>The pancreas</h4>
        <p>A gland behind the stomach. Clusters of beta cells in it make the hormone <b>insulin</b>.</p></div>
      <div class="dx-step"><b>THE HORMONE</b><h4>Insulin opens the door</h4>
        <p>After a meal, insulin helps cells take sugar (glucose) out of the blood to use as energy.</p></div>
      <div class="dx-step"><b>THE PROBLEM</b><h4>When insulin falls short</h4>
        <p>In diabetes the body makes too little insulin, or cells respond to it poorly. Glucose then builds up in the blood.</p></div>
      <div class="dx-step"><b>THE CLUES</b><h4>What the model reads</h4>
        <p><b>HbA1c</b> shows average blood sugar over 2-3 months; <b>blood glucose</b> shows it right now.
        Age, BMI and health history add context.</p></div>
    </div>""")


def render_manual(model, schema) -> None:
    st.html('<p style="margin:.2rem 0 .6rem;color:var(--muted)">Fill in every field. Nothing is '
            'pre-filled, so the result reflects only what you enter.</p>')
    values = input_fields("m", schema)
    problems, warnings = validate(values, schema)
    notes_block(problems, warnings, show_missing=any(v is not None for v in values.values()))
    if st.button("Predict Diabetes Risk", type="primary", key="m_predict", disabled=bool(problems)):
        run_prediction(model, schema, values, "Manual input")
    if problems:
        st.caption("The button unlocks when every field has a valid value.")


def render_result(model, schema) -> None:
    res = st.session_state.get("dx_result")
    if not res:
        return
    positive = res["label"] == 1
    p = res["probability"]
    accent = "#D1344F" if positive else "#1F9D78"
    heading = "Higher diabetes risk indicated" if positive else "Lower diabetes risk indicated"
    sub = ("The model's prediction for these values is <b>positive for diabetes</b>."
           if positive else "The model's prediction for these values is <b>negative for diabetes</b>.")
    chips = "".join(f"<span>{esc(LABELS.get(c, c))}: {esc(describe_value(c, res['values'][c]))}</span>"
                    for c in schema.columns)
    st.html(f"""
    <div class="section"><h2>Your Result</h2>
    <div class="dx-result" style="--accent:{accent}">
      <div class="tag">Model prediction · {esc(res['source'])}</div>
      <h2>{heading}</h2><p class="sub">{sub}</p>
      <div class="dx-prob"><strong>{p * 100:.0f}%</strong>
        <span>of the model's decision trees voted “diabetes” for these values</span></div>
      <div class="dx-bar"><u style="left:50%"></u><i style="left:{p * 100:.1f}%"></i></div>
      <div class="dx-scale"><span>0%</span><span>50% · the model's decision point</span><span>100%</span></div>
      <div class="dx-inputs">{chips}</div>
    </div></div>""")

    st.html('<div class="dx-note"><b>About the probability.</b> This model is a Random Forest trained with '
            'balanced class weights. The percentage is the share of its trees that vote “diabetes”. It is '
            'a useful relative score, <b>not a calibrated chance</b> of having diabetes, and no clinically '
            'validated Low / Medium / High thresholds exist for it. So Healthora shows the prediction and '
            'this score, but does <b>not</b> assign a risk category.</div>')

    if DATASET_PATH.is_file():
        try:
            summary, table = heldout_summary(model, MODEL_PATH.stat().st_mtime)
            with st.expander("How reliable is this score? (checked on held-out records)"):
                st.write(
                    f"I re-created the 80/20 split used in `train_models.py` and scored the "
                    f"{summary['n']:,} held-out records the model never trained on. At the 50% decision "
                    f"point: accuracy {summary['accuracy'] * 100:.1f}%, recall {summary['recall'] * 100:.1f}%, "
                    f"precision {summary['precision'] * 100:.1f}% (diabetes is "
                    f"{summary['prevalence'] * 100:.1f}% of these records).")
                show = table.rename(columns={"range": "Model score", "count": "Held-out records",
                                             "mean": "Actually had diabetes"})
                show["Actually had diabetes"] = (show["Actually had diabetes"] * 100).round(1).astype(str) + "%"
                st.dataframe(show, hide_index=True)
                st.caption("Reading the table: if the score and the “actually had diabetes” column differed "
                           "a lot, the score would not be a true probability. Public datasets like this one "
                           "are not a substitute for clinical validation.")
        except Exception as error:                            # keep the page usable
            st.caption(f"Held-out check unavailable: {error}")

    st.write("")
    if st.button("🔍 Why This Prediction?", type="primary", key="dx_why"):
        st.session_state["dx_shap"] = True


def render_shap(model, schema) -> None:
    res = st.session_state.get("dx_result")
    if not res or not st.session_state.get("dx_shap"):
        return
    try:
        with st.spinner("Computing SHAP values for this prediction…"):
            exp = explain(model, schema, res["row"])
            fig = shap_figure(exp, res["row"], schema)
    except ImportError:
        st.error("SHAP is not installed. Run:  python -m pip install shap matplotlib")
        return

    grouped = exp["grouped"]
    ordered = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)
    ups = [(c, v) for c, v in ordered if v > 0.0005]
    downs = [(c, v) for c, v in ordered if v < -0.0005]
    total = exp["base"] + sum(grouped.values())

    st.html('<div class="section"><h2>Why This Prediction?</h2></div>')
    st.write(
        f"SHAP starts from the model's average output (**{exp['base'] * 100:.1f}%**) and adds or subtracts each "
        f"input's contribution to reach this prediction (**{total * 100:.1f}%**). "
        f"Red bars push the score **up**; blue bars push it **down**.")
    st.pyplot(fig)
    import matplotlib.pyplot as plt
    plt.close(fig)
    st.caption("Chart units are probability points of the model's score. Multi-category inputs "
               "(gender, smoking history) are shown as one bar each.")

    def driver(col, amount, direction):
        value = describe_value(col, res["values"][col])
        verb = "raised" if direction == "up" else "lowered"
        css = "dx-up" if direction == "up" else "dx-down"
        sign = "+" if direction == "up" else "−"
        return (f'<div class="dx-driver {css}"><div class="amt">{sign}{abs(amount) * 100:.1f} pts</div>'
                f'<div><p><b>{esc(LABELS.get(col, col))}: {esc(value)}</b> {verb} the score.</p>'
                f'<small>{esc(PLAIN.get(col, ""))}</small></div></div>')

    top = ordered[0]
    st.html(f'<div class="dx-note"><b>Most influential input:</b> {esc(LABELS.get(top[0], top[0]))} '
            f'({esc(describe_value(top[0], res["values"][top[0]]))}), moving the score by '
            f'{top[1] * 100:+.1f} points.</div>')
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Pushing the risk score up")
        st.html("".join(driver(c, v, "up") for c, v in ups) or
                '<div class="dx-note">Nothing pushed the score up noticeably.</div>')
    with right:
        st.markdown("#### Pulling the risk score down")
        st.html("".join(driver(c, v, "down") for c, v in downs) or
                '<div class="dx-note">Nothing pulled the score down noticeably.</div>')
    st.html('<div class="dx-note"><b>Keep in mind:</b> SHAP explains how <i>this model</i> reached its output '
            'from patterns in its training data. It shows association, not medical cause, and it cannot tell '
            'you what to do about a result.</div>')


def render_disclaimer() -> None:
    st.html(f'<div class="disclaimer"><strong>⚕️ Disclaimer:</strong> {esc(DISCLAIMER)}</div>'
            '<div class="credit">3D anatomy: BodyParts3D, © The Database Center for Life Science, '
            'licensed under CC BY 4.0. GLB packaging: enriquekalven/human-body-atlas.</div>')


def render_page() -> None:
    render_intro()

    if not MODEL_PATH.is_file():
        st.error(f"Model file not found: `{MODEL_PATH}`. Place your trained `diabetes_model.pkl` in the "
                 "`models` folder (run `python train_models.py` if you have not trained it yet).")
        render_disclaimer()
        return
    try:
        model = load_model()
        schema = read_schema(model)
    except Exception as error:
        st.error(f"The diabetes model could not be loaded: {error}\n\nThe pickle needs the same "
                 "scikit-learn version that trained it (see requirements.txt).")
        render_disclaimer()
        return
    if schema.problems:
        for problem in schema.problems:
            st.error(problem)
        render_disclaimer()
        return

    render_manual(model, schema)

    render_result(model, schema)
    render_shap(model, schema)
    render_disclaimer()
