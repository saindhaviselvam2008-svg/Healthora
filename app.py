"""Healthora app: Dashboard + Diabetes, Heart Disease and Kidney Disease Prediction.

Run with:  python -m streamlit run app.py --theme.base light
The trained models are loaded only on the prediction pages, never on the Dashboard.
"""

import base64

import streamlit as st

from anatomy_viewer import render_viewer

st.set_page_config(
    page_title="Healthora | Dashboard",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="auto",
)

# The 3D organ model (BodyParts3D, CC BY 4.0) is loaded by anatomy_viewer.py.
VIEWER_HEIGHT = 640        # height of BOTH the Welcome card and the 3D viewer card

# ---------------------------------------------------------------------------
# Page styles
# ---------------------------------------------------------------------------
PAGE_CSS = """
<style>
:root{
  --bg:#F4F6FF; --blue:#6688CC; --peri:#A5B4FC; --lav:#E9EAFE;
  --violet:#8B5CF6; --card:#FFFFFF; --text:#344563; --muted:#5F6F8F;
}
.stApp{background:var(--bg); color:var(--text);}
header[data-testid="stHeader"]{background:transparent;}
[data-testid="stMainBlockContainer"]{max-width:1280px; padding:2.4rem 2.2rem 2rem;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{color:var(--text); letter-spacing:-.01em;}
.stApp p{color:var(--text);}

/* Sidebar */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#FFFFFF 0%,#E9EAFE 100%);
  border-right:1px solid #DDE1FA;}
.side-logo{display:flex; align-items:center; gap:.6rem; font-size:1.55rem; font-weight:800;
  color:var(--text);}
.side-logo span{display:grid; place-items:center; width:42px; height:42px; border-radius:13px;
  background:linear-gradient(135deg,var(--peri),var(--violet)); font-size:1.25rem;}
.side-heading{margin:1.3rem 0 .2rem; font-size:.82rem; font-weight:700; color:var(--muted);}
.nav-active{padding:.68rem .9rem; border-radius:12px; font-weight:650; color:#fff;
  background:linear-gradient(100deg,var(--blue),var(--violet));
  box-shadow:0 8px 18px rgba(139,92,246,.25);}
[data-testid="stSidebar"] .stButton button{justify-content:flex-start; border-radius:12px;
  background:rgba(255,255,255,.7); border:1px solid #DDE1FA; color:var(--muted);}
[data-testid="stSidebar"] .stButton button p{color:var(--muted);}
.side-note{font-size:.76rem; color:var(--muted); margin:.1rem 0;}
.side-footer{margin-top:2.2rem; padding:1rem; border-radius:16px; text-align:center;
  font-weight:700; color:var(--text); background:#fff; border:1px solid #DDE1FA;}

/* Branding */
.brand h1{margin:0; padding:0; font-size:2.5rem; font-weight:800;}
.brand p{margin:.15rem 0 0; color:var(--blue); font-size:1.05rem; font-weight:500;}
.divider{height:3px; margin:1rem 0 .6rem; border-radius:3px;
  background:linear-gradient(90deg,var(--violet),var(--peri) 40%,transparent);}

/* Welcome */
.welcome{padding:2rem; border-radius:24px; border:1px solid #E1E4FB;
  background:linear-gradient(150deg,#FFFFFF 35%,#E9EAFE);
  box-shadow:0 12px 30px rgba(102,136,204,.12);
  box-sizing:border-box; height:__VIEWER_HEIGHT__px; display:flex; flex-direction:column;
  justify-content:center;}
.welcome .cta{align-self:flex-start;}
.welcome h2{margin:0 0 .9rem; padding:0; font-size:2rem;}
.welcome p{font-size:1rem; line-height:1.7; margin:0 0 .85rem;}
.chips{display:flex; flex-wrap:wrap; gap:.5rem; margin:1.1rem 0 1.4rem;}
.chips span{padding:.35rem .8rem; border-radius:99px; font-size:.84rem; font-weight:600;
  background:#fff; border:1px solid var(--peri); color:var(--text);}
.stApp a.cta{display:inline-block; padding:.8rem 1.35rem; border-radius:13px; color:#fff;
  font-weight:700; text-decoration:none;
  background:linear-gradient(100deg,var(--blue),var(--violet));
  box-shadow:0 10px 22px rgba(139,92,246,.28); transition:transform .2s, box-shadow .2s;}
.stApp a.cta:hover{transform:translateY(-2px); box-shadow:0 14px 26px rgba(139,92,246,.36);}
.viewer-title{margin:0 0 .1rem; font-size:1.45rem; font-weight:750; color:var(--text);}
.viewer-sub{margin:0; font-size:.86rem; color:var(--muted);}

/* Sections and cards */
.section{margin-top:1.6rem; scroll-margin-top:4rem;}
.section h2{font-size:1.45rem; margin:0 0 1rem; padding:0;}
.grid{display:grid; gap:1.1rem;}
.grid-3{grid-template-columns:repeat(3,minmax(0,1fr));}
.grid-4{grid-template-columns:repeat(4,minmax(0,1fr));}
.card{background:var(--card); border:1px solid #E3E6FA; border-radius:20px; padding:1.35rem;
  box-shadow:0 8px 22px rgba(102,136,204,.10); transition:transform .2s, box-shadow .2s;}
.card:hover{transform:translateY(-4px); box-shadow:0 16px 30px rgba(102,136,204,.18);}
.card h3{font-size:1.1rem; margin:.9rem 0 .4rem; padding:0;}
.card p{font-size:.9rem; line-height:1.55; color:var(--muted); margin:0;}
.disease{display:flex; flex-direction:column; align-items:flex-start;}
.art{align-self:stretch; display:grid; place-items:center; height:150px; border-radius:15px;
  background:linear-gradient(145deg,#F4F6FF,#E9EAFE);}
.art img{width:150px; height:130px; object-fit:contain;}
.label{display:inline-block; margin-top:1rem; padding:.3rem .7rem; border-radius:99px;
  font-size:.74rem; font-weight:700; color:#5B35B5; background:var(--lav);}
.icon{display:grid; place-items:center; width:46px; height:46px; border-radius:14px;
  font-size:1.35rem; background:var(--lav);}
.step-no{font-size:.76rem; font-weight:700; color:var(--violet); margin-top:.9rem !important;}
.step-no + h3{margin-top:.15rem;}
.highlight{display:flex; align-items:center; gap:.8rem; font-weight:650; font-size:.93rem;
  padding:1rem; border-radius:16px; background:#fff; border:1px solid #E3E6FA;}
.disclaimer{margin-top:1.8rem; padding:1.1rem 1.3rem; border-radius:16px; line-height:1.6;
  background:#FFFFFF; border:1px solid var(--peri); border-left:6px solid var(--violet);
  font-size:.92rem;}
.credit{margin-top:.8rem; font-size:.75rem; color:var(--muted); text-align:center;}

@media (max-width:1000px){
  .st-key-hero-row [data-testid="stHorizontalBlock"]{flex-direction:column;}
  .st-key-hero-row [data-testid="stColumn"]{width:100% !important; flex:1 1 auto !important;
    min-width:0 !important;}
  .welcome{height:auto;}
  .grid-3{grid-template-columns:1fr;}
  .grid-4{grid-template-columns:repeat(2,minmax(0,1fr));}
}
@media (max-width:600px){
  [data-testid="stMainBlockContainer"]{padding:3.5rem 1rem 1.5rem;}
  .grid-4{grid-template-columns:1fr;}
  .welcome{padding:1.35rem;}
  .brand h1{font-size:2rem;}
}
</style>
""".replace("__VIEWER_HEIGHT__", str(VIEWER_HEIGHT))

# ---------------------------------------------------------------------------
# Original, simplified medical illustrations (SVG)
# ---------------------------------------------------------------------------
PANCREAS_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 130">
<path d="M22 48C34 30 55 38 66 50C80 60 98 46 118 38C136 31 153 36 148 48C142 62 120 62 102 70
C84 78 74 86 62 84C56 96 48 108 36 103C22 97 14 66 22 48Z" fill="#F4C27A" stroke="#C9894A" stroke-width="2.5"/>
<path d="M35 83C50 70 60 66 76 68C98 66 116 52 140 45" fill="none" stroke="#8B5CF6" stroke-width="3" stroke-linecap="round"/>
<path d="M50 72L45 56M67 67L66 56M88 65L95 75M108 56L104 47M124 50L129 57" stroke="#8B5CF6" stroke-width="2" stroke-linecap="round"/>
<g fill="#E8A65D"><circle cx="31" cy="58" r="4"/><circle cx="48" cy="46" r="3"/><circle cx="43" cy="95" r="4"/>
<circle cx="80" cy="77" r="3"/><circle cx="114" cy="62" r="3"/><circle cx="132" cy="39" r="3"/></g></svg>"""

HEART_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 130">
<path d="M58 40V8H72V40" fill="#7796D8" stroke="#4F6FAF" stroke-width="2"/>
<path d="M75 46C72 20 84 8 98 12C111 16 112 30 111 44H97C98 30 95 25 90 26C85 28 87 36 89 46Z" fill="#E4687A" stroke="#B64458" stroke-width="2"/>
<path d="M84 15L82 4H89L91 13M96 13L101 3L108 6L103 16" fill="#E4687A" stroke="#B64458" stroke-width="2"/>
<path d="M54 42C40 46 36 66 46 84C58 106 86 122 106 122C122 112 132 84 124 62C118 44 100 38 86 46C76 38 64 38 54 42Z" fill="#E87D8C" stroke="#B64458" stroke-width="2.5"/>
<path d="M54 42C40 46 36 66 46 84C50 91 56 97 62 102C68 82 66 56 74 41C68 39 60 40 54 42Z" fill="#D9687C"/>
<path d="M76 46C98 40 108 52 96 58C88 62 78 56 76 46Z" fill="#7796D8"/>
<path d="M82 56C84 74 96 86 100 112M86 70L106 78M92 84L82 96M54 62C62 68 66 66 70 60" fill="none" stroke="#A92F45" stroke-width="2.5" stroke-linecap="round"/></svg>"""

KIDNEY_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 130">
<path d="M78 8C114 6 136 34 134 66C132 100 108 124 82 120C62 117 54 100 62 86C68 76 68 56 60 46C50 30 58 10 78 8Z" fill="#C9686F" stroke="#9C3F4C" stroke-width="2.5"/>
<path d="M80 18C108 17 124 40 123 66C121 93 103 111 85 109C74 107 70 98 76 90C83 78 82 54 74 43C66 32 68 20 80 18Z" fill="#EFA7A2"/>
<g fill="#A94B5B"><path d="M88 24L108 33L88 48Z"/><path d="M118 52L117 76L94 64Z"/><path d="M110 94L90 104L88 80Z"/></g>
<path d="M89 48L78 62M94 64H78M88 80L77 68" stroke="#F6D77A" stroke-width="7" stroke-linecap="round"/>
<path d="M80 66C60 66 48 80 46 124" fill="none" stroke="#F0C95C" stroke-width="7" stroke-linecap="round"/>
<path d="M74 55C58 55 42 54 18 54" fill="none" stroke="#D84F5F" stroke-width="7" stroke-linecap="round"/>
<path d="M74 72C58 70 42 70 18 70" fill="none" stroke="#6688CC" stroke-width="8" stroke-linecap="round"/></svg>"""


def svg_image(svg: str, alt: str) -> str:
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{encoded}" alt="{alt}">'


# ---------------------------------------------------------------------------
# Page sections
# ---------------------------------------------------------------------------
def go_to(page: str) -> None:
    st.session_state["page"] = page


def render_sidebar() -> None:
    page = st.session_state.get("page", "dashboard")
    with st.sidebar:
        st.html('<div class="side-logo"><span>💜</span>Healthora</div>')
        for key, label, icon in (
            ("dashboard", "Dashboard", "🏠"),
            ("diabetes", "Diabetes Prediction", "🩸"),
            ("heart", "Heart Disease Prediction", "❤️"),
            ("ckd", "Kidney Disease Prediction", "🫘"),
        ):
            if page == key:
                st.html(f'<div class="nav-active">{icon}&nbsp; {label}</div>')
            else:
                st.button(f"{icon}  {label}", key=f"nav_{key}", width="stretch",
                          on_click=go_to, args=(key,))


def render_branding() -> None:
    st.html('<div class="brand"><h1>Healthora 💜</h1>'
            '<p>Understand Your Health. Explore the Insights.</p></div>'
            '<div class="divider"></div>')


def render_welcome() -> None:
    # Both cards are exactly VIEWER_HEIGHT tall, so their top and bottom edges line up.
    with st.container(key="hero-row"):
        left, right = st.columns([1, 1], gap="large")
        with left:
            st.html("""
            <div class="welcome">
              <h2>Welcome to Healthora!</h2>
              <p>Healthora is an Explainable AI-Based Multi-Disease Prediction System that uses
                 Machine Learning to explore potential health risks.</p>
              <p>Our platform focuses on three major health conditions: Diabetes, Heart Disease
                 and Chronic Kidney Disease.</p>
              <p>Enter health parameters, explore model predictions and understand the features
                 influencing the results through Explainable AI.</p>
              <div class="chips"><span>🩸 Diabetes</span><span>❤️ Heart Disease</span>
                 <span>🫘 Kidney Disease</span></div>
              <a class="cta" href="#modules" target="_self">Explore the prediction modules ↓</a>
            </div>
            """)
        with right:
            render_viewer(
                "body", "Explore the Human Body",
                "Heart, kidneys and pancreas are highlighted inside the body.",
                VIEWER_HEIGHT, "Interactive 3D model of the internal organs")


def render_disease_cards() -> None:
    cards = (
        (PANCREAS_SVG, "Illustration of a pancreas", "Diabetes",
         "Understand potential diabetes risk through important health parameters."),
        (HEART_SVG, "Illustration of a human heart", "Heart Disease",
         "Explore cardiovascular risk indicators and their influence on prediction."),
        (KIDNEY_SVG, "Illustration of a kidney cross-section", "Chronic Kidney Disease",
         "Explore kidney-related health indicators and potential risk patterns."),
    )
    body = "".join(
        f'<div class="card disease"><div class="art">{svg_image(svg, alt)}</div>'
        f'<h3>{title}</h3><p>{text}</p>'
        f'<span class="label">Machine Learning Prediction</span></div>'
        for svg, alt, title, text in cards
    )
    st.html(f'<div class="section" id="modules"><h2>Disease Overview</h2>'
            f'<div class="grid grid-3">{body}</div></div>')


def render_workflow() -> None:
    steps = (
        ("📝", "Enter Health Parameters", "Users provide relevant health information."),
        ("⚙️", "Machine Learning Analysis", "Trained models analyse the submitted parameters."),
        ("📊", "Prediction Results", "The system presents the model's prediction."),
        ("💡", "Explainable AI Insights",
         "SHAP helps users understand the features influencing the result."),
    )
    body = "".join(
        f'<div class="card"><div class="icon">{icon}</div><p class="step-no">Step {number}</p>'
        f'<h3>{title}</h3><p>{text}</p></div>'
        for number, (icon, title, text) in enumerate(steps, start=1)
    )
    st.html(f'<div class="section"><h2>How Healthora Works</h2>'
            f'<div class="grid grid-4">{body}</div></div>')


def render_highlights() -> None:
    highlights = (
        ("🩺", "Multi-Disease Prediction"),
        ("🤖", "Machine Learning Based Analysis"),
        ("🔍", "Explainable AI with SHAP"),
        ("🖥️", "User-Friendly Healthcare Interface"),
    )
    body = "".join(
        f'<div class="highlight"><div class="icon">{icon}</div><div>{text}</div></div>'
        for icon, text in highlights
    )
    st.html(f'<div class="section"><h2>Project Highlights</h2>'
            f'<div class="grid grid-4">{body}</div></div>')


def render_footer() -> None:
    st.html(
        '<div class="disclaimer"><strong>⚕️ Medical Disclaimer:</strong> Healthora is an '
        'educational and preliminary health risk-screening tool. Its predictions are not '
        'medical diagnoses and should not replace consultation with qualified healthcare '
        'professionals.</div>'
        '<div class="credit">3D anatomy: BodyParts3D, © The Database Center for Life Science, '
        'licensed under CC BY 4.0. GLB packaging: enriquekalven/human-body-atlas.</div>'
    )


def main() -> None:
    st.html(PAGE_CSS)
    render_sidebar()
    render_branding()
    page = st.session_state.get("page")
    if page == "diabetes":
        from diabetes_page import render_page      # loads the model only on this page
        render_page()
        return
    if page == "heart":
        from heart_page import render_page         # loads the model only on this page
        render_page()
        return
    if page == "ckd":
        from ckd_page import render_page           # loads the model only on this page
        render_page()
        return
    render_welcome()
    render_disease_cards()
    render_workflow()
    render_highlights()
    render_footer()


if __name__ == "__main__":
    main()
