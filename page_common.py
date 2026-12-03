"""Healthora - shared building blocks for the Heart Disease and CKD prediction pages.

These pages follow the Diabetes page step by step (same layout, same prediction flow, same
SHAP explanation; manual input only). The CSS and a few small helpers are imported from
diabetes_page.py so the three prediction pages share one look.

Nothing is retrained. Each page loads the model file saved by train_models.py with joblib and
calls `predict` / `predict_proba`; SHAP values come from that same model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from diabetes_page import (  # reused as-is: one OCR / PDF implementation for the whole project
    DISCLAIMER,
    PAGE_EXTRA_CSS,
    esc,
    notes_block,
)
from organ_viewer import render_organ_viewer

HEAD_MISSING = ("", "?", "NA", "N/A", "nan")


# ---------------------------------------------------------------------------
# Page description objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Feature:
    """One model input as shown to the user. Labels/limits are display and validation only;
    which columns are required always comes from the loaded model itself."""
    col: str
    label: str
    kind: str = "number"                  # "number" | "choice"
    unit: str = ""
    lo: float = 0.0                       # hard entry limits for number inputs
    hi: float = 0.0
    step: float = 1.0
    integer: bool = False
    placeholder: str = ""
    help: str = ""
    options: tuple = ()                   # choice: ((model value, label shown), ...)
    radio: bool = False                   # choice shown as Yes/No style radio buttons
    plain: str = ""                       # plain-language description used in the SHAP section


@dataclass
class DiseaseSpec:
    key: str                              # short prefix for session-state keys, e.g. "hd"
    name: str                             # "Heart Disease"
    short: str                            # "heart disease"
    emoji: str
    model_paths: list                     # preferred model file first
    dataset_path: Path
    target: str
    target_map: dict | None               # text target -> 0/1 (CKD); None when already numeric
    features: list
    sections: list                        # [(title, [col, ...]), ...]
    fallback_range: dict
    viewer_mode: str
    viewer_alt: str
    lead: str
    intro_cards: str                      # inner HTML of the four explanation cards
    ignored: dict = field(default_factory=dict)       # model columns the user cannot supply -> why
    extra_notes: Callable | None = None   # (model, schema, result, model_path) -> [html notes]
    positive_heading: str = ""
    negative_heading: str = ""
    positive_phrase: str = ""
    negative_phrase: str = ""
    vote_word: str = ""


@dataclass
class Schema:
    columns: list                         # exact order the model was fitted with
    numeric: list
    categorical: dict                     # column -> categories seen in training
    inputs: list                          # columns the user is asked for
    ignored: list                         # model columns the user cannot supply (e.g. "id")
    problems: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Model, schema, training data
# ---------------------------------------------------------------------------
def pick_model_path(spec: DiseaseSpec):
    for path in spec.model_paths:
        if Path(path).is_file():
            return Path(path)
    return None


@st.cache_resource(show_spinner="Loading the trained model…")
def load_model(path: str, modified: float):
    return joblib.load(path)


def feature_map(spec: DiseaseSpec) -> dict:
    return {f.col: f for f in spec.features}


def read_schema(model, spec: DiseaseSpec) -> Schema:
    """Read the required inputs from the fitted pipeline itself - nothing is assumed."""
    pre = model.named_steps["preprocessor"]
    columns = [str(c) for c in model.feature_names_in_]
    numeric, categorical = [], {}
    for name, transformer, cols in pre.transformers_:
        if name == "remainder" or isinstance(transformer, str):
            continue
        cols = [str(c) for c in cols]
        if not cols:                                   # e.g. the heart model has no text columns
            continue
        if name == "numeric":
            numeric = cols
        elif name == "categorical":
            encoder = transformer.named_steps["encoder"]
            categorical = {c: [str(v) for v in cats] for c, cats in zip(cols, encoder.categories_)}
    ignored = [c for c in columns if c in spec.ignored]
    inputs = [c for c in columns if c not in spec.ignored]
    problems = []
    wanted = {f.col for f in spec.features}
    if set(inputs) != wanted:
        problems.append(
            f"The loaded model expects different columns than this page ({sorted(set(inputs) ^ wanted)}). "
            "Please check the model file against the dataset.")
    feats = feature_map(spec)
    for col, cats in categorical.items():
        f = feats.get(col)
        if f and f.kind == "choice":
            unknown = [str(v) for v, _ in f.options if str(v) not in cats]
            if unknown:
                problems.append(f"{f.label}: the model does not know the option(s) {unknown} "
                                f"(it learned {cats}).")
    return Schema(columns, numeric, categorical, inputs, ignored, problems)


def load_training_frame(spec: DiseaseSpec, schema: Schema | None = None):
    """Re-create the data preparation of train_models.py (same cleaning, same target mapping)."""
    data = pd.read_csv(spec.dataset_path)
    data.columns = data.columns.str.strip()
    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].str.strip()
        data[col] = data[col].replace(list(HEAD_MISSING), pd.NA)
    data = data.dropna(subset=[spec.target])
    X, y = data.drop(columns=[spec.target]), data[spec.target]
    for col in X.select_dtypes(include=["object", "string"]).columns:
        converted = pd.to_numeric(X[col], errors="coerce")
        if converted.notna().mean() >= 0.8:
            X[col] = converted
    if spec.target_map:
        y = y.astype(str).str.strip().str.lower().map(spec.target_map)
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid].astype(int)
    else:
        y = pd.to_numeric(y, errors="raise")
    if schema is not None:                    # a model that stores a column as a number needs numbers
        for col in schema.numeric:
            if col in X and not pd.api.types.is_numeric_dtype(X[col]):
                X[col] = pd.to_numeric(X[col], errors="coerce")
    return X, y


@st.cache_data(show_spinner=False)
def train_range(_spec: DiseaseSpec, cache_key: str) -> dict:
    result = dict(_spec.fallback_range)
    if Path(_spec.dataset_path).is_file():
        try:
            X, _ = load_training_frame(_spec)
            for col in _spec.fallback_range:
                if col in X:
                    v = pd.to_numeric(X[col], errors="coerce")
                    result[col] = (float(v.min()), float(v.max()))
        except Exception:
            pass
    return result


def positive_index(model) -> int:
    return [int(c) for c in model.classes_].index(1)


def match_category(value, categories: list):
    """Spelling the model learned for a number it stores as text (e.g. 7800 -> '7800')."""
    for cat in categories:
        try:
            if abs(float(cat) - float(value)) < 1e-9:
                return cat
        except ValueError:
            continue
    return None


def predict(model, spec: DiseaseSpec, schema: Schema, values: dict) -> dict:
    """One-row DataFrame in the exact training column order -> the pipeline's own prediction."""
    data, unseen = {}, []
    for col in schema.columns:
        if col in schema.ignored:
            data[col] = np.nan                       # left missing: the pipeline's own imputer handles it
        elif col in schema.categorical:
            v = values[col]
            if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
                m = match_category(v, schema.categorical[col])
                if m is None:
                    unseen.append(col)
                data[col] = m if m is not None else f"{v:g}"
            else:
                data[col] = str(v)
        else:
            data[col] = float(values[col])
    row = pd.DataFrame([data], columns=schema.columns)
    for col in schema.numeric:
        row[col] = row[col].astype("float64")
    proba = float(model.predict_proba(row)[0][positive_index(model)])
    label = int(model.predict(row)[0])
    return {"row": row, "label": label, "probability": proba, "unseen": unseen}


# ---------------------------------------------------------------------------
# Held-out check of the score (reproduces the split used in train_models.py)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Checking the model on held-out data…")
def heldout_summary(_model, _spec: DiseaseSpec, cache_key: str):
    from sklearn.model_selection import train_test_split

    schema = read_schema(_model, _spec)
    X, y = load_training_frame(_spec, schema)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cols = list(_model.feature_names_in_)
    pos = positive_index(_model)
    proba = _model.predict_proba(X_test[cols])[:, pos]
    pred = (proba >= 0.5).astype(int)
    truth = y_test.values
    tp = int(((pred == 1) & (truth == 1)).sum())
    summary = {
        "n": int(len(truth)),
        "accuracy": float((pred == truth).mean()),
        "recall": tp / max(1, int((truth == 1).sum())),
        "precision": tp / max(1, int((pred == 1).sum())),
        "prevalence": float(truth.mean()),
        "id_check": None,
    }
    if schema.ignored:                                # what happens when the ignored columns are missing
        blanked = X_test[cols].copy()
        for col in schema.ignored:
            blanked[col] = np.nan
        p2 = _model.predict_proba(blanked)[:, pos]
        summary["id_check"] = {
            "columns": list(schema.ignored),
            "neg_real": float(proba[truth == 0].mean()), "neg_blank": float(p2[truth == 0].mean()),
            "pos_real": float(proba[truth == 1].mean()), "pos_blank": float(p2[truth == 1].mean()),
        }
    n_bins = 10 if len(truth) >= 500 else 5
    edges = np.round(np.linspace(0, 1, n_bins + 1), 2)
    bins = pd.cut(proba, edges, include_lowest=True)
    table = (pd.DataFrame({"bin": bins, "y": truth})
             .groupby("bin", observed=False)["y"].agg(["count", "mean"]).reset_index())
    table["range"] = [f"{int(round(i.left * 100))}-{int(round(i.right * 100))}%" for i in table["bin"]]
    return summary, table[["range", "count", "mean"]]


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Preparing the SHAP explainer…")
def get_explainer(_model, cache_key: str):
    import shap
    return shap.TreeExplainer(_model.named_steps["classifier"])


def encoded_owners(pre) -> list:
    """For every column the preprocessor outputs, the original input column it came from."""
    owners = []
    for name, transformer, cols in pre.transformers_:
        if name == "remainder" or isinstance(transformer, str):
            continue
        cols = [str(c) for c in cols]
        if not cols:
            continue
        if name == "numeric":
            owners += cols
        else:
            encoder = transformer.named_steps["encoder"]
            for col, cats in zip(cols, encoder.categories_):
                owners += [col] * len(cats)
    return owners


def explain(model, schema: Schema, row: pd.DataFrame, cache_key: str) -> dict:
    """Real SHAP values for this one row, summed back onto the model's original inputs."""
    pre = model.named_steps["preprocessor"]
    explainer = get_explainer(model, cache_key)
    x = pre.transform(row)
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    names = [str(n) for n in pre.get_feature_names_out()]
    owners = encoded_owners(pre)
    if len(owners) != len(names):
        raise RuntimeError("Could not match the model's encoded columns to the original inputs.")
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
    for owner, value in zip(owners, values):
        grouped[owner] += float(value)
    return {"grouped": grouped, "base": base}


def describe_value(spec: DiseaseSpec, col: str, value) -> str:
    f = feature_map(spec).get(col)
    if f is None:
        return "not provided"
    if f.kind == "choice":
        return dict(f.options).get(value, str(value))
    shown = f"{float(value):.0f}" if f.integer else f"{float(value):g}"
    return f"{shown} {f.unit}".strip()


def label_of(spec: DiseaseSpec, col: str) -> str:
    f = feature_map(spec).get(col)
    return f.label if f else spec.ignored.get(col, (col, ""))[0]


def shap_figure(spec: DiseaseSpec, result: dict, row: pd.DataFrame, schema: Schema, values: dict):
    import matplotlib.pyplot as plt
    import shap

    cols = schema.columns
    shown = min(len(cols), 14)
    explanation = shap.Explanation(
        values=np.array([result["grouped"][c] for c in cols]),
        base_values=result["base"],
        data=np.array([describe_value(spec, c, values[c]) if c in values else "not provided"
                       for c in cols], dtype=object),
        feature_names=[label_of(spec, c) for c in cols],
    )
    plt.close("all")
    shap.plots.waterfall(explanation, max_display=shown, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8.2, max(4.6, 0.34 * shown + 1.6))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(values: dict, spec: DiseaseSpec, schema: Schema, cache_key: str):
    """Return (blocking problems, soft warnings). Predict only when there are no problems."""
    problems, warnings = [], []
    ranges = train_range(spec, cache_key)
    feats = feature_map(spec)
    for col in schema.inputs:
        f, value = feats[col], values.get(col)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            problems.append(f"{f.label} is missing")
            continue
        if f.kind == "number":
            if not f.lo <= value <= f.hi:
                problems.append(f"{f.label} must be between {f.lo:g} and {f.hi:g} {f.unit}".strip())
                continue
            if col in ranges:
                lo, hi = ranges[col]
                if not lo <= value <= hi:
                    warnings.append(f"{f.label} ({value:g}) is outside the range in the training data "
                                    f"({lo:g}-{hi:g}); the model has not seen values like this, so treat "
                                    f"the result with extra caution.")
            if col in schema.categorical and match_category(value, schema.categorical[col]) is None:
                warnings.append(
                    f"{f.label} ({value:g}) is not one of the {len(schema.categorical[col])} exact values "
                    "this model file saw in training. The file stores this input as text labels, so an "
                    "unseen value is ignored by the model (it contributes nothing to the result).")
        elif col in schema.categorical and str(value) not in schema.categorical[col]:
            problems.append(f"{f.label} '{value}' is not a category the model knows")
    return problems, warnings


# ---------------------------------------------------------------------------
# Extra styling for the pieces that are new on these pages
# ---------------------------------------------------------------------------
EXTRA_CSS = """
<style>
.hx-sec{margin:1.15rem 0 .25rem; font-size:.78rem; font-weight:800; letter-spacing:.06em;
  text-transform:uppercase; color:var(--violet);}
.hx-id{border-left:5px solid #8B5CF6; background:#F5F0FF;}
</style>
"""


# ---------------------------------------------------------------------------
# Input widgets (Manual Input)
# ---------------------------------------------------------------------------
def draw_widget(f: Feature, key: str):
    label = f"{f.label} ({f.unit})" if f.unit else f.label
    if f.kind == "number":
        if f.integer:
            return st.number_input(label, int(f.lo), int(f.hi), value=None, step=int(f.step), key=key,
                                   placeholder=f.placeholder, help=f.help or None)
        decimals = max(0, -int(np.floor(np.log10(f.step)))) if f.step < 1 else 0
        return st.number_input(label, float(f.lo), float(f.hi), value=None, step=float(f.step),
                               format=f"%.{decimals}f", key=key, placeholder=f.placeholder,
                               help=f.help or None)
    names = dict(f.options)
    values = [v for v, _ in f.options]
    if f.radio:
        return st.radio(label, values, index=None, horizontal=True, key=key,
                        format_func=lambda v, m=names: m[v], help=f.help or None)
    return st.selectbox(label, values, index=None, key=key, placeholder="Select",
                        format_func=lambda v, m=names: m[v], help=f.help or None)


def input_fields(spec: DiseaseSpec, schema: Schema, prefix: str) -> dict:
    """Draw the model's input fields. Empty fields stay empty: nothing is pre-filled or guessed."""
    feats = feature_map(spec)
    values: dict = {}
    for title, cols in spec.sections:
        cols = [c for c in cols if c in schema.inputs]
        if not cols:
            continue
        st.html(f'<div class="hx-sec">{esc(title)}</div>')
        for i in range(0, len(cols), 3):
            row = st.columns(3, gap="medium")
            for col, slot in zip(cols[i:i + 3], row):
                with slot:
                    values[col] = draw_widget(feats[col], f"{prefix}_{col}")
    return values


def run_prediction(model, spec, schema, values, source: str) -> None:
    result = predict(model, spec, schema, values)
    st.session_state[f"{spec.key}_result"] = {**result, "source": source, "values": dict(values)}
    st.session_state[f"{spec.key}_shap"] = False


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def render_intro(spec: DiseaseSpec) -> None:
    st.html(PAGE_EXTRA_CSS)
    st.html(EXTRA_CSS)
    st.html(f'<div class="dx-hero"><h1>{esc(spec.name)} Risk Prediction {spec.emoji}</h1>'
            f'<p class="lead">{esc(spec.lead)}</p></div><div class="divider"></div>')
    render_organ_viewer(spec.viewer_mode, 560, spec.viewer_alt)
    st.html(f'<div class="dx-steps">{spec.intro_cards}</div>')


def render_manual(model, spec, schema, cache_key) -> None:
    st.html('<p style="margin:.2rem 0 .6rem;color:var(--muted)">Fill in every field. Nothing is '
            'pre-filled, so the result reflects only what you enter.</p>')
    values = input_fields(spec, schema, f"{spec.key}m")
    problems, warnings = validate(values, spec, schema, cache_key)
    notes_block(problems, warnings, show_missing=any(v is not None for v in values.values()))
    if st.button(f"Predict {spec.name} Risk", type="primary", key=f"{spec.key}m_predict",
                 disabled=bool(problems)):
        run_prediction(model, spec, schema, values, "Manual input")
    if problems:
        st.caption("The button unlocks when every field has a valid value.")


def render_result(model, spec, schema, model_path: Path, cache_key) -> None:
    res = st.session_state.get(f"{spec.key}_result")
    if not res:
        return
    positive = res["label"] == 1
    p = res["probability"]
    accent = "#D1344F" if positive else "#1F9D78"
    heading = spec.positive_heading if positive else spec.negative_heading
    sub = (f"The model's prediction for these values is <b>{spec.positive_phrase}</b>." if positive
           else f"The model's prediction for these values is <b>{spec.negative_phrase}</b>.")
    chips = "".join(f"<span>{esc(label_of(spec, c))}: {esc(describe_value(spec, c, res['values'][c]))}</span>"
                    for c in schema.inputs)
    st.html(f"""
    <div class="section"><h2>Your Result</h2>
    <div class="dx-result" style="--accent:{accent}">
      <div class="tag">Model prediction · {esc(res['source'])}</div>
      <h2>{heading}</h2><p class="sub">{sub}</p>
      <div class="dx-prob"><strong>{p * 100:.0f}%</strong>
        <span>of the model's decision trees voted “{esc(spec.vote_word)}” for these values</span></div>
      <div class="dx-bar"><u style="left:50%"></u><i style="left:{p * 100:.1f}%"></i></div>
      <div class="dx-scale"><span>0%</span><span>50% · the model's decision point</span><span>100%</span></div>
      <div class="dx-inputs">{chips}</div>
    </div></div>""")
    st.caption(f"Model file used: models/{model_path.name}")

    if spec.extra_notes:
        for note in spec.extra_notes(model, schema, res, model_path):
            st.html(note)
    if res.get("unseen"):
        names = ", ".join(label_of(spec, c) for c in res["unseen"])
        st.html(f'<div class="dx-note dx-warn">⚠️ <b>Ignored by the model:</b> the value you gave for {esc(names)} '
                'is not one of the exact values this model file saw in training, so it did not influence '
                'the result.</div>')

    st.html(f'<div class="dx-note"><b>About the percentage.</b> This model is a Random Forest trained with '
            'balanced class weights. The percentage is the share of its trees that vote '
            f'“{esc(spec.vote_word)}”. It is a useful relative score, <b>not a calibrated chance</b> of having '
            f'{esc(spec.short)}, and the dataset is far too small to derive clinically defensible Low / Medium / '
            'High thresholds. So Healthora shows the prediction and this score, but does <b>not</b> assign a '
            'risk category.</div>')

    if Path(spec.dataset_path).is_file():
        try:
            summary, table = heldout_summary(model, spec, cache_key)
            with st.expander("How reliable is this score? (checked on held-out records)"):
                st.write(
                    f"I re-created the 80/20 split used in `train_models.py` and scored the "
                    f"{summary['n']:,} held-out records the model never trained on. At the 50% decision "
                    f"point: accuracy {summary['accuracy'] * 100:.1f}%, recall {summary['recall'] * 100:.1f}%, "
                    f"precision {summary['precision'] * 100:.1f}% ({spec.short} is "
                    f"{summary['prevalence'] * 100:.1f}% of these records).")
                show = table.rename(columns={"range": "Model score", "count": "Held-out records",
                                             "mean": f"Actually had {spec.short}"})
                column = f"Actually had {spec.short}"
                show[column] = (show[column] * 100).round(1).astype(str) + "%"
                st.dataframe(show, hide_index=True)
                if summary["id_check"]:
                    c = summary["id_check"]
                    st.write(
                        f"**Check of the `{', '.join(c['columns'])}` column:** with it left missing (as it must be "
                        f"for a real person), the average score of held-out records that truly are *not* "
                        f"{spec.short} changes from {c['neg_real'] * 100:.0f}% to {c['neg_blank'] * 100:.0f}%; "
                        f"for records that truly are {spec.short} it changes from {c['pos_real'] * 100:.0f}% "
                        f"to {c['pos_blank'] * 100:.0f}%.")
                st.caption(f"Only {summary['n']} records were held out, so every figure here is rough. Reading "
                           "the table: if the score and the “actually had” column differed a lot, the score "
                           "would not be a true probability. Public datasets are not a substitute for "
                           "clinical validation.")
        except Exception as error:                            # keep the page usable
            st.caption(f"Held-out check unavailable: {error}")

    st.write("")
    if st.button("🔍 Why This Prediction?", type="primary", key=f"{spec.key}_why"):
        st.session_state[f"{spec.key}_shap"] = True


def render_shap(model, spec, schema, model_path: Path, cache_key) -> None:
    res = st.session_state.get(f"{spec.key}_result")
    if not res or not st.session_state.get(f"{spec.key}_shap"):
        return
    try:
        with st.spinner("Computing SHAP values for this prediction…"):
            exp = explain(model, schema, res["row"], cache_key)
            fig = shap_figure(spec, exp, res["row"], schema, res["values"])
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
    st.caption("Chart units are probability points of the model's score. Inputs with several categories "
               "are shown as one bar each. Small contributions beyond the 14 largest are summed in one bar.")

    feats = feature_map(spec)
    max_listed = 8

    def driver(col, amount, direction):
        verb = "raised" if direction == "up" else "lowered"
        css = "dx-up" if direction == "up" else "dx-down"
        sign = "+" if direction == "up" else "−"
        if col in schema.ignored:
            title = f"{esc(label_of(spec, col))}"
            detail = esc(spec.ignored[col][1])
            return (f'<div class="dx-driver {css}"><div class="amt">{sign}{abs(amount) * 100:.1f} pts</div>'
                    f'<div><p><b>{title}</b> {verb} the score.</p><small>{detail}</small></div></div>')
        value = describe_value(spec, col, res["values"][col])
        return (f'<div class="dx-driver {css}"><div class="amt">{sign}{abs(amount) * 100:.1f} pts</div>'
                f'<div><p><b>{esc(feats[col].label)}: {esc(value)}</b> {verb} the score.</p>'
                f'<small>{esc(feats[col].plain)}</small></div></div>')

    top = ordered[0]
    top_value = (esc(describe_value(spec, top[0], res["values"][top[0]])) if top[0] in res["values"]
                 else "not provided")
    st.html(f'<div class="dx-note"><b>Most influential input:</b> {esc(label_of(spec, top[0]))} '
            f'({top_value}), moving the score by {top[1] * 100:+.1f} points.</div>')
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Pushing the risk score up")
        st.html("".join(driver(c, v, "up") for c, v in ups[:max_listed]) or
                '<div class="dx-note">Nothing pushed the score up noticeably.</div>')
        if len(ups) > max_listed:
            st.caption(f"{len(ups) - max_listed} smaller upward contributions not listed (see the chart).")
    with right:
        st.markdown("#### Pulling the risk score down")
        st.html("".join(driver(c, v, "down") for c, v in downs[:max_listed]) or
                '<div class="dx-note">Nothing pulled the score down noticeably.</div>')
        if len(downs) > max_listed:
            st.caption(f"{len(downs) - max_listed} smaller downward contributions not listed (see the chart).")
    st.html('<div class="dx-note"><b>Keep in mind:</b> SHAP explains how <i>this model</i> reached its output '
            'from patterns in its training data. It shows association, not medical cause, and it cannot tell '
            'you what to do about a result.</div>')


def render_disclaimer() -> None:
    st.html(f'<div class="disclaimer"><strong>⚕️ Disclaimer:</strong> {esc(DISCLAIMER)}</div>'
            '<div class="credit">3D anatomy: BodyParts3D, © The Database Center for Life Science, '
            'licensed under CC BY 4.0. GLB packaging: enriquekalven/human-body-atlas.</div>')


def render_disease_page(spec: DiseaseSpec) -> None:
    render_intro(spec)

    model_path = pick_model_path(spec)
    if model_path is None:
        names = " or ".join(f"`models/{Path(p).name}`" for p in spec.model_paths)
        st.error(f"Model file not found. Place your trained {names} in the `models` folder "
                 "(run `python train_models.py` if you have not trained it yet).")
        render_disclaimer()
        return
    modified = model_path.stat().st_mtime
    cache_key = f"{spec.key}:{model_path.name}:{modified}"
    try:
        model = load_model(str(model_path), modified)
        schema = read_schema(model, spec)
    except Exception as error:
        st.error(f"The {spec.short} model could not be loaded: {error}\n\nThe pickle needs the same "
                 "scikit-learn version that trained it (see requirements.txt).")
        render_disclaimer()
        return
    if schema.problems:
        for problem in schema.problems:
            st.error(problem)
        render_disclaimer()
        return
    if spec.extra_notes:
        for note in spec.extra_notes(model, schema, None, model_path):
            st.html(note)

    render_manual(model, spec, schema, cache_key)

    render_result(model, spec, schema, model_path, cache_key)
    render_shap(model, spec, schema, model_path, cache_key)
    render_disclaimer()
