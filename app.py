"""
Employee Burnout Risk Predictor
MS Business Analytics capstone: Streamlit application

Pages
    1. Workforce Dashboard   company-wide burnout overview with filters
    2. Predict Burnout       score a single employee and explain the result
    3. What-if Simulator     test how changing work conditions moves the score
    4. Insights & About      model drivers, performance, recommendations, limitations

The model is a Ridge regression pipeline (preprocessing + model) trained in the
project notebook and saved as burnout_model.joblib.
"""

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =============================================================
# Page configuration
# =============================================================
st.set_page_config(
    page_title="Burnout Risk Predictor",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================
# Constants: palette, risk bands, feature metadata
# =============================================================
PALETTE = {
    "primary": "#1F4E79",
    "light": "#A9C4DE",
    "accent": "#E4572E",
    "positive": "#2A9D8F",
    "muted": "#C9D3DD",
    "text": "#1F2933",
    "subtext": "#6B7785",
    "grid": "#E6EBF0",
}
RISK_COLORS = {"Low": "#2A9D8F", "Moderate": "#F4A261", "High": "#E4572E"}
RISK_ORDER = ["Low", "Moderate", "High"]
LEVEL_ORDER = ["Junior", "Mid", "Senior", "Lead", "Director"]

# Final test-set performance from the notebook (Phase 5, Step 3)
TEST_METRICS = {"MAE": 5.51, "RMSE": 6.97, "R2": 0.826}

# Human-readable labels for every model input
LABELS = {
    "department": "Department",
    "level": "Job level",
    "tenure_years": "Tenure (years)",
    "team_size": "Team size",
    "remote_days_week": "Remote days / week",
    "weekly_hours": "Weekly hours",
    "overtime_hours": "Overtime hours / week",
    "meeting_hours_week": "Meeting hours / week",
    "manager_support": "Manager support (1–10)",
    "autonomy": "Autonomy (1–10)",
    "workload": "Workload (1–10)",
    "salary_percentile": "Salary percentile",
    "pto_days_taken": "PTO days taken",
    "commute_min": "Commute (minutes)",
    "sleep_hours": "Sleep hours / night",
    "recent_promotion": "Recent promotion",
    "company_layoffs_recently": "Recent layoffs",
}

# Plain-language explanations shown in the "?" tooltip next to every input
HELP = {
    "department": "The team or function the employee works in.",
    "level": "Seniority in the organisation, from Junior (entry level) to Director (senior leadership).",
    "tenure_years": "How many years the employee has worked at the company.",
    "team_size": "Number of people in the employee's immediate team.",
    "remote_days_week": "Days per week the employee works from home (0 = fully in office, 5 = fully remote).",
    "weekly_hours": "Total hours the employee works in a typical week, including overtime.",
    "overtime_hours": "Hours worked beyond the normal working week. More overtime usually means higher burnout.",
    "meeting_hours_week": "Hours per week spent in meetings, which reduces time for focused work.",
    "manager_support": "How supported the employee feels by their manager: guidance, recognition and help with problems. 1 = very low, 10 = very high. Higher support lowers burnout.",
    "autonomy": "How much freedom the employee has to decide how, when and in what order to do their work. 1 = told exactly what to do, 10 = full control. More autonomy lowers burnout.",
    "workload": "How heavy the employee's workload feels compared with the time available. 1 = very light, 10 = overwhelming. The strongest driver of burnout.",
    "salary_percentile": "Where the employee's pay ranks in the company. 50 = middle, 90 = paid more than 90% of colleagues.",
    "pto_days_taken": "Paid time off (vacation days) taken in the last year. Taking time off helps recovery.",
    "commute_min": "One-way travel time to the office, in minutes.",
    "sleep_hours": "Average hours of sleep per night. Less sleep is linked to higher burnout.",
    "recent_promotion": "Turn on if the employee was promoted recently.",
    "company_layoffs_recently": "Turn on if the company had layoffs recently. Layoffs add stress and raise burnout by about 3 points.",
}

# Factors HR can realistically influence (used in the What-if Simulator)
LEVERS = ["workload", "overtime_hours", "manager_support", "autonomy",
          "pto_days_taken", "sleep_hours", "meeting_hours_week"]

# Practical HR actions linked to each driver
ACTIONS = {
    "workload": "Rebalance workload or reprioritise deliverables with the manager.",
    "overtime_hours": "Cap overtime and review staffing on peak projects.",
    "weekly_hours": "Review total hours; protect evenings and weekends.",
    "manager_support": "Schedule regular 1:1s and coach the manager on support behaviours.",
    "autonomy": "Give more control over how and when work gets done.",
    "pto_days_taken": "Encourage the employee to plan and take time off.",
    "sleep_hours": "Promote recovery: no late meetings, wellbeing resources.",
    "meeting_hours_week": "Cut recurring meetings; introduce focus time blocks.",
    "company_layoffs_recently": "Communicate openly about job security after layoffs.",
}


# =============================================================
# Styling
# =============================================================
st.markdown(
    f"""
    <style>
        .block-container {{ padding-top: 2rem; padding-bottom: 2rem; max-width: 1250px; }}
        h1, h2, h3 {{ color: {PALETTE['text']}; }}
        .page-subtitle {{ color: {PALETTE['subtext']}; font-size: 1.02rem; margin-top: -0.6rem; margin-bottom: 1.4rem; }}
        .kpi-card {{
            background: #FFFFFF; border: 1px solid {PALETTE['grid']}; border-radius: 12px;
            padding: 1rem 1.2rem; box-shadow: 0 1px 3px rgba(31, 41, 51, 0.04);
        }}
        .kpi-label {{ color: {PALETTE['subtext']}; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; }}
        .kpi-value {{ color: {PALETTE['text']}; font-size: clamp(1.2rem, 2.1vw, 1.9rem); white-space: nowrap; font-weight: 700; line-height: 1.2; }}
        .kpi-note {{ color: {PALETTE['subtext']}; font-size: 0.82rem; }}
        .risk-badge {{
            display: inline-block; padding: 0.35rem 0.9rem; border-radius: 999px;
            color: white; font-weight: 700; font-size: 1rem; white-space: nowrap;
        }}
        .section-note {{ color: {PALETTE['subtext']}; font-size: 0.9rem; }}
        .action-item {{
            border-left: 3px solid {PALETTE['accent']}; padding: 0.4rem 0.8rem; margin-bottom: 0.5rem;
            background: #FBFCFD; border-radius: 0 8px 8px 0;
        }}
        div[data-testid="stSidebarNav"] {{ display: none; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================
# Data and model loading (cached so they load only once)
# =============================================================
@st.cache_resource
def load_model():
    return joblib.load("burnout_model.joblib")


@st.cache_data
def load_data():
    data = pd.read_csv("employee_burnout_attrition.csv")
    data["risk_band"] = assign_risk_band(data["burnout_score"])
    return data


def assign_risk_band(scores):
    """Convert burnout scores into Low (<40), Moderate (40–60) and High (≥60) bands."""
    return pd.cut(scores, bins=[-np.inf, 40, 60, np.inf], labels=RISK_ORDER, right=False)


def risk_of(score):
    return "Low" if score < 40 else "Moderate" if score < 60 else "High"


model = load_model()
data = load_data()
FEATURES = list(LABELS.keys())
NUMERIC_INPUTS = [c for c in FEATURES if c not in ["department", "level",
                                                     "recent_promotion", "company_layoffs_recently"]]

# Reference profile: the "typical employee" (medians and most common categories)
REFERENCE = {c: float(data[c].median()) for c in NUMERIC_INPUTS}
REFERENCE.update({
    "department": data["department"].mode()[0],
    "level": data["level"].mode()[0],
    "recent_promotion": 0,
    "company_layoffs_recently": 0,
})


# =============================================================
# Model helpers
# =============================================================
def predict(profile):
    """Predict a burnout score (clipped to 0–100) for one employee profile."""
    score = model.predict(pd.DataFrame([profile])[FEATURES])[0]
    return float(np.clip(score, 0, 100))


def driver_contributions(profile):
    """
    Explain a prediction relative to the typical employee.

    For a linear model, each feature's contribution is its coefficient times the
    difference between this employee's (transformed) value and the reference value.
    One-hot department columns are grouped back into a single 'Department' driver.
    """
    pre = model.named_steps["preprocess"]
    coefs = model.named_steps["model"].coef_
    names = pre.get_feature_names_out()

    x = pre.transform(pd.DataFrame([profile])[FEATURES])[0]
    ref = pre.transform(pd.DataFrame([REFERENCE])[FEATURES])[0]
    contrib = pd.Series(coefs * (x - ref), index=names)

    grouped = contrib.groupby(lambda n: "department" if n.startswith("department_") else n).sum()
    grouped.index = [LABELS.get(i, i) for i in grouped.index]
    return grouped


def unit_effects():
    """Change in burnout score for a one-unit increase in each numeric input."""
    pre = model.named_steps["preprocess"]
    coefs = pd.Series(model.named_steps["model"].coef_, index=pre.get_feature_names_out())
    scaler = pre.named_transformers_["num"]
    effects = coefs[NUMERIC_INPUTS] / scaler.scale_
    effects["company_layoffs_recently"] = coefs["company_layoffs_recently"]
    effects["recent_promotion"] = coefs["recent_promotion"]
    effects["level"] = coefs["level"]
    return effects


# =============================================================
# Chart helpers
# =============================================================
def base_layout(fig, height=360, title=None, subtitle=None):
    """Apply the project's clean chart style to a Plotly figure."""
    title_text = None
    if title:
        title_text = f"<b>{title}</b>"
        if subtitle:
            title_text += f"<br><span style='font-size:12px;color:{PALETTE['subtext']}'>{subtitle}</span>"
    fig.update_layout(
        height=height,
        title={"text": title_text, "x": 0, "xanchor": "left", "font": {"size": 16, "color": PALETTE["text"]}},
        font={"family": "sans-serif", "color": PALETTE["text"], "size": 12},
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin={"l": 10, "r": 20, "t": 70 if title else 20, "b": 10},
        showlegend=False,
    )
    fig.update_traces(cliponaxis=False, selector={"type": "bar"})
    fig.update_xaxes(gridcolor=PALETTE["grid"], zeroline=False, linecolor=PALETTE["muted"])
    fig.update_yaxes(gridcolor=PALETTE["grid"], zeroline=False, linecolor=PALETTE["muted"])
    return fig


def gauge(score, title="Predicted burnout score", height=280, number_size=44):
    band = risk_of(score)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"font": {"size": number_size, "color": PALETTE["text"]}, "valueformat": ".1f"},
        title={"text": title, "font": {"size": 14, "color": PALETTE["subtext"]}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": PALETTE["muted"]},
            "bar": {"color": RISK_COLORS[band], "thickness": 0.28},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "#E3F2EF"},
                {"range": [40, 60], "color": "#FDF0E4"},
                {"range": [60, 100], "color": "#FBE5DF"},
            ],
        },
    ))
    fig.update_layout(height=height, margin={"l": 25, "r": 25, "t": 50, "b": 10}, paper_bgcolor="white")
    return fig


def kpi(label, value, note=""):
    st.markdown(
        f"<div class='kpi-card'><div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div><div class='kpi-note'>{note}</div></div>",
        unsafe_allow_html=True,
    )


def risk_badge(band):
    st.markdown(
        f"<span class='risk-badge' style='background:{RISK_COLORS[band]}'>{band} risk</span>",
        unsafe_allow_html=True,
    )


def contribution_chart(contrib, top_n=8):
    """Horizontal bar chart of the drivers pushing the score up (coral) or down (teal)."""
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(top_n).sort_values()
    colors = [PALETTE["accent"] if v > 0 else PALETTE["positive"] for v in top]
    fig = go.Figure(go.Bar(
        x=top.values, y=top.index, orientation="h", marker_color=colors,
        text=[f"{v:+.1f}" for v in top.values], textposition="outside",
        hovertemplate="%{y}: %{x:+.1f} points<extra></extra>",
    ))
    pad = max(abs(top.values).max() * 1.3, 2)
    fig.update_xaxes(range=[-pad, pad], title="Points vs typical employee")
    return base_layout(fig, height=360, title="What is driving this score",
                       subtitle="Coral raises burnout, teal lowers it, relative to the typical employee")


# =============================================================
# Sidebar navigation
# =============================================================
with st.sidebar:
    st.markdown("## 🧭 Burnout Risk Predictor")
    st.divider()
    page = st.radio(
        "Navigate",
        ["📊  Workforce Dashboard", "🔮  Predict Burnout", "🎛️  What-if Simulator", "💡  Insights & About"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(
        f"<div class='section-note'><b>Model:</b> Ridge regression<br>"
        f"<b>Test accuracy:</b> MAE {TEST_METRICS['MAE']} pts · R² {TEST_METRICS['R2']}</div>",
        unsafe_allow_html=True,
    )


# =============================================================
# Page 1: Workforce Dashboard
# =============================================================
def page_dashboard():
    st.title("Workforce Burnout Dashboard")
    st.markdown("<div class='page-subtitle'>A company-wide view of burnout risk across 10,000 employees</div>",
                unsafe_allow_html=True)

    # --- Filters ---
    f1, f2 = st.columns(2)
    depts = f1.multiselect("Department", sorted(data["department"].unique()), placeholder="All departments",
                           help="Show only the selected departments. Leave empty to include all.")
    levels = f2.multiselect("Job level", LEVEL_ORDER, placeholder="All levels",
                            help="Show only the selected job levels. Leave empty to include all.")

    view = data.copy()
    if depts:
        view = view[view["department"].isin(depts)]
    if levels:
        view = view[view["level"].isin(levels)]
    if view.empty:
        st.warning("No employees match the selected filters.")
        return

    high = view[view["risk_band"] == "High"]

    # --- KPI cards ---
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Employees", f"{len(view):,}", "in current selection")
    with k2:
        kpi("Average burnout", f"{view['burnout_score'].mean():.1f}", "score out of 100")
    with k3:
        kpi("High risk", f"{len(high) / len(view):.0%}", f"{len(high):,} employees scoring 60+")
    with k4:
        rate = high["attrition_12m"].mean() if len(high) else 0
        kpi("Attrition among high risk", f"{rate:.0%}",
            f"vs {view['attrition_12m'].mean():.0%} overall")

    st.write("")

    # --- Risk mix and burnout by level ---
    c1, c2 = st.columns([1, 1.4])
    with c1:
        counts = view["risk_band"].value_counts().reindex(RISK_ORDER).fillna(0)
        fig = go.Figure(go.Pie(
            labels=counts.index, values=counts.values, hole=0.62,
            marker={"colors": [RISK_COLORS[r] for r in counts.index], "line": {"color": "white", "width": 2}},
            textinfo="percent", textfont={"size": 13, "color": "white"},
            hovertemplate="%{label}: %{value:,} employees<extra></extra>", sort=False,
        ))
        fig.add_annotation(text=f"<b>{len(view):,}</b><br><span style='font-size:11px'>employees</span>",
                           showarrow=False, font={"size": 18, "color": PALETTE["text"]})
        base_layout(fig, height=360, title="Risk mix", subtitle="Low < 40 · Moderate 40–60 · High ≥ 60")
        fig.update_layout(showlegend=True, legend={"orientation": "h", "y": -0.05, "x": 0.5, "xanchor": "center"})
        st.plotly_chart(fig, width="stretch")

    with c2:
        mix = (view.groupby("level", observed=True)["risk_band"].value_counts(normalize=True)
                   .unstack().reindex(LEVEL_ORDER).dropna(how="all").fillna(0) * 100)
        fig = go.Figure()
        for band in RISK_ORDER:
            fig.add_bar(y=mix.index, x=mix[band], name=band, orientation="h",
                        marker_color=RISK_COLORS[band],
                        text=[f"{v:.0f}%" if v >= 6 else "" for v in mix[band]],
                        textposition="inside", insidetextfont={"color": "white"},
                        hovertemplate=f"{band}: %{{x:.1f}}%<extra></extra>")
        base_layout(fig, height=360, title="Risk mix by job level", subtitle="Share of employees in each risk band")
        fig.update_layout(barmode="stack", showlegend=True,
                          legend={"orientation": "h", "y": -0.12, "x": 0.5, "xanchor": "center"})
        fig.update_xaxes(range=[0, 100], ticksuffix="%")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")

    # --- Burnout by department and high-risk profile ---
    c3, c4 = st.columns([1.2, 1])
    with c3:
        dept = view.groupby("department")["burnout_score"].mean().sort_values()
        overall = view["burnout_score"].mean()
        fig = go.Figure(go.Bar(
            x=dept.values, y=dept.index, orientation="h",
            marker_color=[PALETTE["accent"] if v == dept.max() else PALETTE["light"] for v in dept.values],
            text=[f"{v:.1f}" for v in dept.values], textposition="outside",
            hovertemplate="%{y}: %{x:.1f}<extra></extra>",
        ))
        fig.add_vline(x=overall, line_dash="dash", line_color=PALETTE["subtext"],
                      annotation_text=f"Average {overall:.1f}", annotation_position="top")
        base_layout(fig, height=400, title="Average burnout by department",
                    subtitle="Highest department highlighted")
        fig.update_xaxes(range=[0, dept.max() * 1.15])
        st.plotly_chart(fig, width="stretch")

    with c4:
        st.markdown("#### How high-risk employees differ")
        st.markdown("<div class='section-note'>Average values: high-risk employees vs everyone else</div>",
                    unsafe_allow_html=True)
        compare_cols = ["workload", "overtime_hours", "weekly_hours", "manager_support",
                        "autonomy", "sleep_hours", "pto_days_taken"]
        others = view[view["risk_band"] != "High"]
        table = pd.DataFrame({
            "Factor": [LABELS[c] for c in compare_cols],
            "High risk": [high[c].mean() for c in compare_cols] if len(high) else [np.nan] * len(compare_cols),
            "Others": [others[c].mean() for c in compare_cols],
        })
        table["Difference"] = table["High risk"] - table["Others"]
        st.dataframe(
            table.style.format({"High risk": "{:.1f}", "Others": "{:.1f}", "Difference": "{:+.1f}"})
                 .map(lambda v: f"color: {PALETTE['accent']}; font-weight: 600" if isinstance(v, float) and v > 0
                      else f"color: {PALETTE['positive']}; font-weight: 600" if isinstance(v, float) and v < 0
                      else "", subset=["Difference"]),
            hide_index=True, width="stretch",
        )
        st.caption("Scores shown are the burnout scores recorded in the dataset.")


# =============================================================
# Shared input form (Predict page)
# =============================================================
def slider_for(col, default, key):
    """Slider bounded by the range seen in the training data."""
    lo, hi = float(data[col].min()), float(data[col].max())
    is_int = pd.api.types.is_integer_dtype(data[col])
    step = 1.0 if is_int else 0.1
    value = float(np.clip(default, lo, hi))
    fmt = "%d" if is_int else "%.1f"
    out = st.slider(LABELS[col], lo, hi, value, step=step, format=fmt, key=key, help=HELP[col])
    return int(out) if is_int else out


def employee_form(prefix):
    profile = {}
    st.markdown("##### Role")
    r1, r2 = st.columns(2)
    profile["department"] = r1.selectbox(LABELS["department"], sorted(data["department"].unique()),
                                         index=sorted(data["department"].unique()).index(REFERENCE["department"]),
                                         key=f"{prefix}_dept", help=HELP["department"])
    profile["level"] = r2.selectbox(LABELS["level"], LEVEL_ORDER,
                                    index=LEVEL_ORDER.index(REFERENCE["level"]), key=f"{prefix}_level",
                                    help=HELP["level"])
    r3, r4 = st.columns(2)
    with r3:
        profile["tenure_years"] = slider_for("tenure_years", REFERENCE["tenure_years"], f"{prefix}_ten")
        profile["salary_percentile"] = slider_for("salary_percentile", REFERENCE["salary_percentile"], f"{prefix}_sal")
    with r4:
        profile["team_size"] = slider_for("team_size", REFERENCE["team_size"], f"{prefix}_team")
        profile["recent_promotion"] = int(st.toggle(LABELS["recent_promotion"], key=f"{prefix}_promo",
                                                         help=HELP["recent_promotion"]))
        profile["company_layoffs_recently"] = int(st.toggle(LABELS["company_layoffs_recently"], key=f"{prefix}_lay",
                                                                 help=HELP["company_layoffs_recently"]))

    st.markdown("##### Workload and hours")
    w1, w2 = st.columns(2)
    with w1:
        profile["workload"] = slider_for("workload", REFERENCE["workload"], f"{prefix}_wl")
        profile["weekly_hours"] = slider_for("weekly_hours", REFERENCE["weekly_hours"], f"{prefix}_wh")
    with w2:
        profile["overtime_hours"] = slider_for("overtime_hours", REFERENCE["overtime_hours"], f"{prefix}_ot")
        profile["meeting_hours_week"] = slider_for("meeting_hours_week", REFERENCE["meeting_hours_week"], f"{prefix}_mt")

    st.markdown("##### Support and recovery")
    s1, s2 = st.columns(2)
    with s1:
        profile["manager_support"] = slider_for("manager_support", REFERENCE["manager_support"], f"{prefix}_ms")
        profile["autonomy"] = slider_for("autonomy", REFERENCE["autonomy"], f"{prefix}_au")
        profile["sleep_hours"] = slider_for("sleep_hours", REFERENCE["sleep_hours"], f"{prefix}_sl")
    with s2:
        profile["pto_days_taken"] = slider_for("pto_days_taken", REFERENCE["pto_days_taken"], f"{prefix}_pto")
        profile["remote_days_week"] = slider_for("remote_days_week", REFERENCE["remote_days_week"], f"{prefix}_rd")
        profile["commute_min"] = slider_for("commute_min", REFERENCE["commute_min"], f"{prefix}_cm")
    return profile


# =============================================================
# Page 2: Predict Burnout
# =============================================================
def page_predict():
    st.title("Predict an Employee's Burnout")
    st.markdown("<div class='page-subtitle'>Enter an employee's work conditions to estimate their burnout "
                "score and see what is driving it</div>", unsafe_allow_html=True)

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        profile = employee_form("p")

    score = predict(profile)
    band = risk_of(score)
    contrib = driver_contributions(profile)
    st.session_state["last_profile"] = profile

    with right:
        st.plotly_chart(gauge(score), width="stretch")
        b1, b2 = st.columns([1, 1.6])
        with b1:
            risk_badge(band)
        with b2:
            st.markdown(f"<div class='section-note'>Typical range: {max(score - TEST_METRICS['MAE'], 0):.0f}"
                        f" to {min(score + TEST_METRICS['MAE'], 100):.0f} (± average model error)</div>",
                        unsafe_allow_html=True)
        if contrib.abs().max() < 0.1:
            st.markdown("#### What is driving this score")
            st.info("This profile matches the typical employee. Change any input to see which factors "
                    "push the score up or down.", icon="ℹ️")
        else:
            st.plotly_chart(contribution_chart(contrib), width="stretch")

        st.markdown("#### Suggested actions")
        raising = contrib[contrib > 0.5].sort_values(ascending=False)
        label_to_col = {v: k for k, v in LABELS.items()}
        shown = 0
        for label, value in raising.items():
            col = label_to_col.get(label)
            if col in ACTIONS and shown < 3:
                st.markdown(f"<div class='action-item'><b>{label}</b> (+{value:.1f} pts): {ACTIONS[col]}</div>",
                            unsafe_allow_html=True)
                shown += 1
        if shown == 0:
            st.success("No major risk drivers. This employee's conditions are at or better than typical.")
        st.caption("Open the What-if Simulator to test how changes would move this score.")


# =============================================================
# Page 3: What-if Simulator
# =============================================================
def page_whatif():
    st.title("What-if Simulator")
    st.markdown("<div class='page-subtitle'>Adjust the factors HR and managers can influence and see the "
                "expected change in burnout</div>", unsafe_allow_html=True)

    base = st.session_state.get("last_profile", REFERENCE.copy())
    source = "the employee from the Predict page" if "last_profile" in st.session_state else "a typical employee"
    st.info(f"Starting point: {source}. Move the sliders to simulate changes.", icon="🎯")

    left, right = st.columns([1, 1.15], gap="large")
    scenario = dict(base)
    with left:
        st.markdown("##### Adjust the levers")
        for col in LEVERS:
            scenario[col] = slider_for(col, base[col], f"w_{col}")

    before, after = predict(base), predict(scenario)
    change = after - before

    with right:
        g1, g2 = st.columns(2)
        g1.plotly_chart(gauge(before, "Current", height=240, number_size=30), width="stretch")
        g2.plotly_chart(gauge(after, "With changes", height=240, number_size=30), width="stretch")

        direction = "lower" if change < 0 else "higher"
        colour = PALETTE["positive"] if change < 0 else PALETTE["accent"] if change > 0 else PALETTE["subtext"]
        st.markdown(
            f"<div style='text-align:center;font-size:1.25rem;'>Expected change: "
            f"<b style='color:{colour}'>{change:+.1f} points</b> "
            f"({risk_of(before)} → {risk_of(after)} risk)</div>",
            unsafe_allow_html=True,
        )
        if abs(change) >= 0.05:
            st.caption(f"The adjusted scenario is {abs(change):.1f} points {direction} than the current situation.")

        # Impact of each lever on its own
        impacts = {}
        for col in LEVERS:
            single = dict(base)
            single[col] = scenario[col]
            impacts[LABELS[col]] = predict(single) - before
        impacts = pd.Series(impacts)
        impacts = impacts[impacts.abs() > 0.05].sort_values()

        if impacts.empty:
            st.markdown("<div class='section-note' style='text-align:center;margin-top:2rem'>"
                        "Move a slider to see each change's impact.</div>", unsafe_allow_html=True)
        else:
            fig = go.Figure(go.Bar(
                x=impacts.values, y=impacts.index, orientation="h",
                marker_color=[PALETTE["positive"] if v < 0 else PALETTE["accent"] for v in impacts.values],
                text=[f"{v:+.1f}" for v in impacts.values], textposition="outside",
                hovertemplate="%{y}: %{x:+.1f} points<extra></extra>",
            ))
            pad = max(abs(impacts.values).max() * 1.35, 1)
            fig.update_xaxes(range=[-pad, pad], title="Change in burnout score (points)")
            base_layout(fig, height=320, title="Impact of each change",
                        subtitle="Effect of each lever on its own · teal reduces burnout")
            st.plotly_chart(fig, width="stretch")


# =============================================================
# Page 4: Insights & About
# =============================================================
def page_insights():
    st.title("Insights & About the Model")
    st.markdown("<div class='page-subtitle'>What drives burnout, how accurate the model is, "
                "and how to use it responsibly</div>", unsafe_allow_html=True)

    # --- Model performance ---
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Final model", "Ridge", "regularised linear regression")
    with k2:
        kpi("Average error (MAE)", f"{TEST_METRICS['MAE']} pts", "on 1,500 unseen employees")
    with k3:
        kpi("RMSE", f"{TEST_METRICS['RMSE']} pts", "penalises large errors")
    with k4:
        kpi("Variance explained", f"{TEST_METRICS['R2']:.0%}", "R² on the test set")

    st.write("")
    c1, c2 = st.columns([1.2, 1], gap="large")

    # --- Drivers: effect of one unit / step change ---
    with c1:
        eff = unit_effects()
        keep = ["workload", "overtime_hours", "manager_support", "autonomy", "sleep_hours",
                "pto_days_taken", "company_layoffs_recently", "meeting_hours_week", "level"]
        names = {**LABELS, "level": "Job level (one step up)"}
        eff = eff[keep].rename(names).sort_values()
        fig = go.Figure(go.Bar(
            x=eff.values, y=eff.index, orientation="h",
            marker_color=[PALETTE["accent"] if v > 0 else PALETTE["positive"] for v in eff.values],
            text=[f"{v:+.2f}" for v in eff.values], textposition="outside",
            hovertemplate="%{y}: %{x:+.2f} points per unit<extra></extra>",
        ))
        pad = abs(eff.values).max() * 1.3
        fig.update_xaxes(range=[-pad, pad], title="Change in burnout score per one-unit increase")
        base_layout(fig, height=430, title="Biggest drivers of burnout",
                    subtitle="Points of burnout per one-unit increase, all else equal")
        st.plotly_chart(fig, width="stretch")

    # --- Model comparison ---
    with c2:
        st.markdown("#### How the final model was chosen")
        comparison = pd.DataFrame({
            "Model": ["Ridge (tuned, α = 50)", "Linear Regression", "Gradient Boosting (tuned)",
                      "Random Forest", "Baseline (average)"],
            "Validation RMSE": [7.14, 7.14, 7.25, 7.70, 16.76],
            "Validation R²": [0.818, 0.818, 0.812, 0.788, -0.003],
        })
        st.dataframe(comparison.style.format({"Validation RMSE": "{:.2f}", "Validation R²": "{:.3f}"}),
                     hide_index=True, width="stretch")
        st.markdown(
            "<div class='section-note'>Ridge matched or beat the more complex tree models, showed almost no "
            "overfitting, and keeps every driver interpretable. Four engineered features were tested and "
            "removed because they did not improve accuracy.</div>", unsafe_allow_html=True)

    st.divider()

    # --- Recommendations and limitations ---
    r1, r2 = st.columns(2, gap="large")
    with r1:
        st.markdown("#### Recommendations for HR")
        for title, text in [
            ("Manage workload actively", "Workload is the strongest driver. Review capacity during planning, "
                                         "not after problems appear."),
            ("Invest in managers", "Manager support is the strongest protective factor. Train managers in "
                                   "regular check-ins and recognition."),
            ("Control overtime", "Each extra overtime hour adds burnout. Set caps and monitor teams that "
                                 "exceed them."),
            ("Protect recovery", "Encourage PTO and healthy sleep; avoid late meetings and after-hours messages."),
            ("Support teams after layoffs", "Recent layoffs raise burnout by about 4 points. Communicate "
                                            "openly and check in with remaining staff."),
        ]:
            st.markdown(f"<div class='action-item'><b>{title}.</b> {text}</div>", unsafe_allow_html=True)

    with r2:
        st.markdown("#### Limitations and responsible use")
        st.markdown(
            """
            - **Synthetic data.** Trained on a simulated company of 10,000 employees, not real people.
            - **Association, not cause.** The model shows which factors move with burnout, not proof that changing them will fix it.
            - **Estimate with uncertainty.** Predictions are typically within about ±5.5 points; errors are larger at the very low and very high ends of the scale.
            - **Decision support only.** Use it to start supportive conversations, never for performance or disciplinary decisions.
            - **Leakage controlled.** Attrition (a result of burnout) and employee ID were excluded from the model.
            """
        )


# =============================================================
# Router
# =============================================================
if page.startswith("📊"):
    page_dashboard()
elif page.startswith("🔮"):
    page_predict()
elif page.startswith("🎛️"):
    page_whatif()
else:
    page_insights()
