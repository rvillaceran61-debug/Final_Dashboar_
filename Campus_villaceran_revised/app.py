import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core

st.set_page_config(
    page_title="Sentiment Analysis of Student Feedback on FHE and TES at ADSSU",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-title { font-size: 2.0rem; font-weight: 800; color: #0b3d5c; margin-bottom: 0.1rem; }
    .main-sub { color: #4a6572; font-size: 0.93rem; margin-bottom: 1.0rem; }
    .kpi-card { background: #f4f8fb; border: 1px solid #d3e2ec; border-radius: 10px;
                padding: 14px 18px; margin-bottom: 8px; }
    .kpi-value { font-size: 1.8rem; font-weight: 800; color: #0b3d5c; line-height: 1.1; }
    .kpi-label { font-size: 0.78rem; color: #4a6572; text-transform: uppercase; letter-spacing: 0.6px; }
    .obj-box { background: #eef3f8; border-left: 5px solid #0b3d5c; border-radius: 6px;
               padding: 10px 14px; font-size: 0.92rem; color: #12324a; margin: 4px 0 14px 0; }
    .interp-box { background: #eef6f1; border-left: 5px solid #2e7d5b; border-radius: 6px;
                  padding: 10px 14px; font-size: 0.9rem; color: #1f3d2f; margin: 6px 0 18px 0; }
    .justify-box { background: #fdf6ec; border-left: 5px solid #b58122; border-radius: 6px;
                   padding: 10px 14px; font-size: 0.9rem; color: #4a3a12; margin-bottom: 16px; }
    .warn-box { background: #fdecec; border-left: 5px solid #b23b3b; border-radius: 6px;
                padding: 10px 14px; font-size: 0.9rem; color: #5c1f1f; margin-bottom: 16px; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label { background: #e8eef3; border: 1px solid #c9d8e3;
        border-radius: 6px; padding: 8px 10px; margin-bottom: 4px; width: 100%; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background: #0b3d5c; border-color: #0b3d5c; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p { color: #ffffff; font-weight: 700; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; flex-wrap: wrap; }
    .stTabs [data-baseweb="tab"] { background: #e8eef3; border: 1px solid #c9d8e3;
        border-radius: 6px; padding: 8px 14px; font-weight: 600; color: #274b63; }
    .stTabs [aria-selected="true"] { background: #0b3d5c !important; color: #ffffff !important;
        border: 1px solid #0b3d5c !important; }
    .stTabs [data-baseweb="tab-highlight"] { display: none; }
    .stTabs [data-baseweb="tab-border"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

GENERAL_OBJECTIVE = (
    "The primary goal of this study is to use data mining and sentiment analysis to investigate students' feedback "
    "in relation to FHE and TES from Agusan del Sur State University, determine sentiments and recurrent issues, "
    "experiences and sentiments expressed by students, evaluate the sentiment classification algorithms, and "
    "communicate results via data visualization and dashboards for evaluation and improvements of the programs "
    "(Lavarias et al., 2025)."
)
OBJECTIVES = {
    1: "Provide description of the demographic and educational profile of the students in the Entry and Exit Survey "
       "databases who participated in the FHE and TES programs at Agusan del Sur State University.",
    2: "Explore students' perceptions, experience, opinions, satisfaction, gains, and problems with FHE and TES "
       "implementation and delivery.",
    3: "Apply and compare selected machine-learning classification algorithms, including Logistic Regression, Naive "
       "Bayes, Support Vector Machine (SVM), Random Forest, and Gradient Boosting, to classify students' textual "
       "feedback into positive, neutral, and negative sentiment categories.",
    4: "Evaluate and determine the best-performing sentiment classification algorithm based on accuracy, precision, "
       "recall, F1-score, and confusion matrix.",
    5: "Visualize and display the identified sentiment patterns, recurrent themes, issues, student experience, and the "
       "results of the classification through data visualization and dashboards.",
}
SENT_COLORS = {"Positive": "#2e7d5b", "Neutral": "#b58122", "Negative": "#b23b3b"}
WAVE_COLORS = {"Entry": "#6aa3c8", "Exit": "#0b3d5c"}


def interp(text):
    st.markdown(f'<div class="interp-box">{text}</div>', unsafe_allow_html=True)


def justify(text):
    st.markdown(f'<div class="justify-box">{text}</div>', unsafe_allow_html=True)


def warn(text):
    st.markdown(f'<div class="warn-box">{text}</div>', unsafe_allow_html=True)


def objective(n, extra=""):
    st.markdown(f'<div class="obj-box"><b>Objective {n}.</b> {OBJECTIVES[n]}{extra}</div>', unsafe_allow_html=True)


def kpi(value, label):
    st.markdown(f'<div class="kpi-card"><div class="kpi-value">{value}</div><div class="kpi-label">{label}</div></div>',
                unsafe_allow_html=True)


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    return "< .001" if p < 0.001 else f"{p:.3f}"


st.markdown('<div class="main-title">Sentiment Analysis of Student Feedback on FHE and TES at Agusan del Sur State University</div>',
            unsafe_allow_html=True)
st.markdown('<div class="main-sub">A Data Mining Approach to Entry and Exit Survey Feedback on RA 10931 Programs</div>',
            unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def read_upload(file_bytes, file_name):
    if file_name.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=0)


@st.cache_resource(show_spinner=False)
def load_survey(file_bytes, file_name, label):
    return core.prep_survey(read_upload(file_bytes, file_name), label)


@st.cache_data(show_spinner=False)
def run_evaluation(texts, labels):
    return core.evaluate_models(list(texts), list(labels))


PAGES = [
    "Overview and Data Quality",
    "Objective 1: Demographic and Educational Profile",
    "Objective 2: Perceptions, Gains, and Problems",
    "Objective 3: Sentiment Categorization and Algorithms",
    "Objective 4: Algorithm Evaluation",
    "Objective 5: Patterns, Themes, and Clusters",
    "Objective 5: Decision Support",
]
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed", key="nav_page")
st.sidebar.markdown("---")
st.sidebar.markdown("### Survey Uploads")
entry_up = st.sidebar.file_uploader("Entry Survey (CSV/Excel)", type=["csv", "xlsx", "xls"], key="entry")
exit_up = st.sidebar.file_uploader("Exit Survey (CSV/Excel)", type=["csv", "xlsx", "xls"], key="exit")

with st.sidebar.expander("Study objectives", expanded=False):
    st.markdown(f"**General objective.** {GENERAL_OBJECTIVE}")
    for k, v in OBJECTIVES.items():
        st.markdown(f"**{k}.** {v}")

if entry_up is None or exit_up is None:
    st.info("Both the Entry Survey and the Exit Survey must be uploaded before the dashboard can load. "
            "No sample or example dataset is provided.")
    st.stop()

try:
    entry = load_survey(entry_up.getvalue(), entry_up.name, "Entry")
    exit_ = load_survey(exit_up.getvalue(), exit_up.name, "Exit")
except Exception as e:  # noqa: BLE001
    st.error(f"Unable to read or process one of the uploaded files: {e}")
    st.stop()

if len(entry.df) == 0 or len(exit_.df) == 0:
    st.info("One or both surveys contain no valid records after preprocessing.")
    st.stop()

combined = pd.concat([entry.df, exit_.df], ignore_index=True, sort=False)
res_opts = ["All"] + sorted(combined["Place of Residence"].dropna().unique().tolist())
focus = st.sidebar.selectbox("Place of Residence (drill-down)", res_opts)
entry_f = entry.df if focus == "All" else entry.df[entry.df["Place of Residence"] == focus]
exit_f = exit_.df if focus == "All" else exit_.df[exit_.df["Place of Residence"] == focus]
filtered = combined if focus == "All" else combined[combined["Place of Residence"] == focus]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Entry:** {entry.report['final']} valid / {entry.report['raw']} raw")
st.sidebar.markdown(f"**Exit:** {exit_.report['final']} valid / {exit_.report['raw']} raw")
st.sidebar.caption("The residence drill-down filters the descriptive tabs. Model evaluation always uses the full Exit "
                   "Survey text corpus.")
for w in entry.warnings + exit_.warnings:
    st.sidebar.warning(w)



# ==============================================================================================
# Overview and data quality
# ==============================================================================================
if page == PAGES[0]:
    st.markdown("#### General objective")
    st.markdown(f'<div class="obj-box">{GENERAL_OBJECTIVE}</div>', unsafe_allow_html=True)
    st.markdown("**How the dashboard answers each objective**")
    st.dataframe(pd.DataFrame({
        "Objective": [f"Objective {k}" for k in OBJECTIVES],
        "Specific objective": list(OBJECTIVES.values()),
        "Dashboard tab": ["Objective 1: Demographic and Educational Profile",
                          "Objective 2: Perceptions, Gains, and Problems",
                          "Objective 3: Sentiment Categorization and Algorithms",
                          "Objective 4: Algorithm Evaluation",
                          "Objective 5: Patterns, Themes, and Clusters; Objective 5: Decision Support"],
        "Main outputs": ["Profile tables and charts by survey wave",
                         "Construct and item comparisons, gains, problems, satisfaction",
                         "Sentiment labels, distribution, cue lexicon, five algorithms",
                         "Accuracy, precision, recall, F1-score, confusion matrix, best model",
                         "Themes, word cloud, correlations, clusters, recommendations"],
    }), use_container_width=True, hide_index=True)

    st.markdown("#### Dataset and data quality")
    c = st.columns(6)
    with c[0]: kpi(entry.report["raw"], "Entry raw records")
    with c[1]: kpi(entry.report["final"], "Entry valid records")
    with c[2]: kpi(f"{entry.report['retention']*100:.1f}%", "Entry retention")
    with c[3]: kpi(exit_.report["raw"], "Exit raw records")
    with c[4]: kpi(exit_.report["final"], "Exit valid records")
    with c[5]: kpi(f"{exit_.report['retention']*100:.1f}%", "Exit retention")
    justify("Retention rate (%) = (valid records ÷ raw records) × 100. Retention describes data quality only; it is not a "
            "finding about the students or the program. Because every available record was analyzed (total enumeration), "
            "no sampling formula was used.")
    rules = pd.DataFrame({
        "Rule": ["Duplicate removal (ignoring the timestamp)", "Whitespace, tag, and invisible-character cleaning",
                 "Records with no Likert-type answer dropped", "Age restricted to 18–27, 28–37, 38–47",
                 "Residence limited to the listed provinces, otherwise 'Other'",
                 "College typed as BSIT or BSIS recoded to CCIS", "Blank, 'N/A', and 'None' answers",
                 "Open-ended answers combined into one feedback text per respondent"],
        "Entry": [f"{entry.report['duplicates']} removed", "Applied", f"{entry.report['dropped_all_likert']} removed",
                  f"{entry.report['invalid_age']} set to missing", "Applied", "Applied", "Treated as no sentiment cue",
                  f"{entry.report['text_respondents']} respondents with text"],
        "Exit": [f"{exit_.report['duplicates']} removed", "Applied", f"{exit_.report['dropped_all_likert']} removed",
                 f"{exit_.report['invalid_age']} set to missing", "Applied", "Applied", "Treated as no sentiment cue",
                 f"{exit_.report['text_respondents']} respondents with text"],
    })
    st.dataframe(rules, use_container_width=True, hide_index=True)

    st.markdown("**Adequacy of the Exit Survey feedback for sentiment analysis**")
    ex_text = exit_.df["Feedback_Text"]
    words = ex_text.str.split().str.len()
    counts = exit_.df["Sentiment"].value_counts()
    adequacy = pd.DataFrame({
        "Criterion": ["Coverage", "Length", "Variety", "Class distribution", "Label validity"],
        "Result": [
            f"{exit_.report['text_respondents']} of {exit_.report['final']} respondents "
            f"({exit_.report['text_respondents']/exit_.report['final']*100:.1f}%) answered at least one open-ended question",
            f"Median {words.median():.0f} words per respondent (mean {words.mean():.1f}, maximum {int(words.max())})",
            f"{ex_text[ex_text.str.len() > 0].nunique()} distinct texts among {int((ex_text.str.len() > 0).sum())} respondents with text",
            ", ".join(f"{k}: {int(counts.get(k, 0))}" for k in ["Positive", "Neutral", "Negative"]),
            "Labels come from a cue-word lexicon, not from human annotators",
        ],
        "Implication": [
            "Enough text to analyze every respondent.",
            "Enough words per respondent to carry an experience, a benefit, a challenge, and a recommendation.",
            "Some short answers repeat across respondents; this lowers independence between records.",
            "Use macro-averaged metrics because the classes are unequal.",
            "Model scores show agreement with the lexicon, not with human judgment.",
        ],
    })
    st.dataframe(adequacy, use_container_width=True, hide_index=True)
    interp("The feedback is adequate for an exploratory, institution-specific sentiment analysis and a comparison of "
           "classifiers. It is not claimed to be sufficient for a generalizable or deployment-grade model.")
    warn("The Entry and Exit Surveys are separate survey waves. The files do not show that an Entry record and an Exit "
         "record came from the same student, so wave comparisons are descriptive and not paired changes.")

# ==============================================================================================
# Objective 1
# ==============================================================================================
if page == PAGES[1]:
    objective(1)
    demo_vars = ["Age", "Sex", "Civil Status", "Place of Residence", "Type of Residence", "College",
                 "Student Status", "Year Level", "Awareness Channel", "Expected Graduation Year", "Years Benefited"]
    present = [v for v in demo_vars if v in filtered.columns and filtered[v].notna().any()]
    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi(len(entry_f), "Entry respondents in view")
    with k2: kpi(len(exit_f), "Exit respondents in view")
    with k3:
        kpi(f"{(exit_f['Sex'] == 'Female').mean()*100:.1f}%" if len(exit_f) else "n/a", "Exit: female")
    with k4:
        kpi(f"{(exit_f['Age'] == '18–27').mean()*100:.1f}%" if len(exit_f) else "n/a", "Exit: aged 18–27")
    var = st.selectbox("Demographic or educational variable", present, key="demo_var")
    rows = []
    for wave, d in (("Entry", entry_f), ("Exit", exit_f)):
        s = d[var].dropna().astype(str)
        if len(s):
            vc = s.value_counts().rename_axis(var).reset_index(name="Count")
            vc["Percent"] = vc["Count"] / vc["Count"].sum() * 100
            vc["Survey"] = wave
            rows.append(vc)
    if rows:
        vc = pd.concat(rows)
        fig = px.bar(vc, x=var, y="Percent", color="Survey", barmode="group", text=vc["Count"],
                     color_discrete_map=WAVE_COLORS, title=f"{var} by survey wave (percent within each wave; labels show counts)")
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)
        tab = vc.pivot_table(index=var, columns="Survey", values=["Count", "Percent"], fill_value=0)
        tab.columns = [f"{b} {a.lower()}" for a, b in tab.columns]
        st.dataframe(tab.round(1), use_container_width=True)
        top = vc.sort_values("Percent", ascending=False).groupby("Survey").head(1)
        interp("Largest group: " + "; ".join(f"{r.Survey} – {r[var]} ({r.Percent:.1f}%)" for _, r in top.iterrows()) +
               ". Percentages are computed within each wave because the two waves have different numbers of respondents.")
    st.markdown("**Respondents by college and place of residence**")
    cross = filtered.pivot_table(index="College", columns=["Survey", "Place of Residence"], values="Respondent",
                                 aggfunc="count", fill_value=0)
    st.dataframe(cross, use_container_width=True)
    justify("Year Level and Awareness Channel were asked only in the Entry Survey; Expected Graduation Year and Years "
            "Benefited were asked only in the Exit Survey. Small cells give unstable subgroup results.")

# ==============================================================================================
# Objective 2
# ==============================================================================================
if page == PAGES[2]:
    objective(2)
    st.markdown("#### Perceptions and satisfaction: Entry compared with Exit")
    cmp_ = core.wave_comparison(entry_f, exit_f)
    if len(cmp_):
        show = cmp_.copy()
        show["p (Welch t)"] = show["p (Welch t)"].map(fmt_p)
        show["p (Mann-Whitney)"] = show["p (Mann-Whitney)"].map(fmt_p)
        st.dataframe(show.round(3), use_container_width=True, hide_index=True)
        melt = cmp_.melt(id_vars="Construct", value_vars=["Entry mean", "Exit mean"], var_name="Survey", value_name="Mean")
        melt["Survey"] = melt["Survey"].str.replace(" mean", "")
        fig = px.bar(melt, x="Construct", y="Mean", color="Survey", barmode="group", color_discrete_map=WAVE_COLORS,
                     title="Mean construct scores by survey wave (1–5 scale, matched items only)")
        fig.update_layout(height=420, yaxis_range=[1, 5])
        st.plotly_chart(fig, use_container_width=True)
        sig = cmp_[cmp_["p (Welch t)"] < 0.05]
        CD = "Cohen's d"
        big = cmp_.reindex(cmp_["Difference (Exit - Entry)"].abs().sort_values(ascending=False).index).iloc[0]
        interp(f"Largest difference: {big['Construct']} (Exit minus Entry = {big['Difference (Exit - Entry)']:+.3f}, "
               f"Cohen's d = {big[CD]:.2f}). Differences were statistically distinguishable for: "
               f"{', '.join(sig['Construct']) if len(sig) else 'none'}. Challenge Level is scored so that a higher value "
               "means more frequent difficulty, so an increase is not an improvement.")
    justify("Composite scores use only matched items: statements with equivalent meaning and the same response scale in both "
            "questionnaires (4 awareness, 5 financial-benefit, 6 service-quality, 9 challenge, and 3 satisfaction items). "
            "The waves are independent groups, so Welch's t-test and the Mann-Whitney test are used, and differences are "
            "not paired changes.")
    with st.expander("Matched items behind each construct"):
        mi = core.matched_item_table(entry, exit_)
        st.dataframe(mi.round(2), use_container_width=True, hide_index=True)

    st.markdown("#### Gains and problems reported in each survey")
    wave = st.radio("Survey wave", ["Exit", "Entry"], horizontal=True, key="gain_wave")
    sv = exit_ if wave == "Exit" else entry
    items = core.item_summary(sv)
    sec_names = [n for n, _ in sv.sections]
    sec = st.selectbox("Questionnaire section", sec_names, key="gain_sec")
    sub = items[items["Section"] == sec].sort_values("% 4-5")
    fig = px.bar(sub, x="% 4-5", y="Item", orientation="h", color="% 4-5", color_continuous_scale="Teal",
                 title=f"{wave} Survey – {sec}: share of respondents answering 4 or 5")
    fig.update_layout(height=max(360, 34 * len(sub) + 140), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(sub.sort_values("% 4-5", ascending=False).round(2), use_container_width=True, hide_index=True)
    chal = items[items["Section"].str.startswith("Challenges")].sort_values("% 4-5", ascending=False)
    gains = items[~items["Section"].str.startswith(("Challenges", "Overall ratings"))].sort_values("% 4-5", ascending=False)
    if len(chal) and len(gains):
        interp(f"Strongest gain in the {wave} Survey: '{gains.iloc[0]['Item']}' ({gains.iloc[0]['% 4-5']:.1f}% agreed or strongly agreed). "
               f"Most frequently reported problem: '{chal.iloc[0]['Item']}' ({chal.iloc[0]['% 4-5']:.1f}% answered frequently or very frequently). "
               "For the challenge items a higher percentage means a larger problem.")
    if wave == "Exit" and exit_.ratings is not None and len(exit_.ratings.columns):
        st.markdown("**Exit Survey overall rating items** (verbal scales recoded 1–5 for description)")
        rr = exit_.ratings.loc[exit_f.index]
        rt = pd.DataFrame({"Mean (1–5)": rr.mean(), "% 4–5": (rr >= 4).mean() * 100, "n": rr.notna().sum()})
        st.dataframe(rt.round(2), use_container_width=True)
        justify("These items use different verbal scales (extent, quality, satisfaction, effectiveness, likelihood) and no "
                "respondent chose a negative option on the satisfaction, overall rating, or effectiveness items, so they show "
                "a ceiling effect and are not compared with the Entry Survey, whose rating items used a frequency scale.")
    st.markdown("#### Satisfaction by place of residence")
    g = filtered.groupby(["Place of Residence", "Survey"])["Satisfaction_Score"].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= 5]
    if len(g):
        fig = px.bar(g, x="Place of Residence", y="mean", color="Survey", barmode="group", text=g["count"],
                     color_discrete_map=WAVE_COLORS, title="Mean satisfaction by residence and wave (labels show n; groups with n < 5 hidden)")
        fig.update_layout(height=400, yaxis_title="Mean satisfaction (1–5)", yaxis_range=[1, 5])
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No residence group has at least five respondents in the current selection.")

# ==============================================================================================
# Objective 3
# ==============================================================================================
if page == PAGES[3]:
    objective(3)
    st.markdown("#### How the feedback was categorized")
    st.markdown(
        "1. The answers of each respondent to the open-ended questions are joined into one feedback text.\n"
        "2. Text is lower-cased and cleaned of tags, invisible characters, and extra spaces.\n"
        "3. Positive and negative cue words are counted as whole words. A cue preceded by a negation within two words "
        "(for example *no problem*, *not good*) counts for the opposite polarity.\n"
        "4. Positive if positive cues outnumber negative cues, Negative if negative cues outnumber positive cues, and "
        "Neutral when the counts are equal (mixed feedback) or no cue is found (including blank answers).\n"
        "5. The label becomes the target class used to train and test the five classifiers.")
    lex = core.lexicon_table()
    with st.expander("Cue-word lexicon used for labeling"):
        st.dataframe(lex, use_container_width=True, hide_index=True)
        st.download_button("Download lexicon (CSV)", lex.to_csv(index=False).encode("utf-8"), "sentiment_lexicon.csv", "text/csv")

    st.markdown("#### Sentiment distribution")
    wave_s = st.radio("Survey wave", ["Exit (primary corpus)", "Entry (comparison)"], horizontal=True, key="sent_wave")
    sd = (exit_f if wave_s.startswith("Exit") else entry_f)
    sc = sd["Sentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"]).fillna(0)
    total = max(int(sc.sum()), 1)
    c = st.columns(4)
    with c[0]: kpi(total, "Responses analyzed")
    with c[1]: kpi(f"{sc['Positive']/total*100:.1f}%", f"Positive ({int(sc['Positive'])})")
    with c[2]: kpi(f"{sc['Neutral']/total*100:.1f}%", f"Neutral ({int(sc['Neutral'])})")
    with c[3]: kpi(f"{sc['Negative']/total*100:.1f}%", f"Negative ({int(sc['Negative'])})")
    pie = px.pie(values=sc.values, names=sc.index, color=sc.index, color_discrete_map=SENT_COLORS,
                 title=f"Sentiment distribution – {wave_s.split(' ')[0]} Survey feedback")
    pie.update_layout(height=380)
    st.plotly_chart(pie, use_container_width=True)
    dom = sc.idxmax()
    interp(f"The largest sentiment class is {dom} ({sc[dom]/total*100:.1f}%). Neutral and Negative responses together make up "
           f"{(sc['Neutral']+sc['Negative'])/total*100:.1f}% of the feedback and show where concerns need review.")
    by_area = sd.groupby(["Place of Residence", "Sentiment"]).size().reset_index(name="Count")
    fig = px.bar(by_area, x="Place of Residence", y="Count", color="Sentiment", barmode="stack",
                 color_discrete_map=SENT_COLORS, title="Sentiment by place of residence")
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Sentiment of each open-ended question (Exit Survey)**")
    qrows = []
    for q in exit_.text.columns:
        lab = exit_.text[q].apply(lambda t: core.label_sentiment(t) if t.strip(" .").lower() not in core.NO_CUE_ANSWERS and t.strip() else "No answer")
        vc = lab.value_counts()
        qrows.append({"Question": q, "Positive": int(vc.get("Positive", 0)), "Neutral": int(vc.get("Neutral", 0)),
                      "Negative": int(vc.get("Negative", 0)), "No answer": int(vc.get("No answer", 0))})
    st.dataframe(pd.DataFrame(qrows), use_container_width=True, hide_index=True)
    st.markdown("**Sample sentiment-labeled responses**")
    smp = sd[sd["Feedback_Text"].str.len() > 0][["Respondent", "Sentiment", "Pos_Cues", "Neg_Cues", "Feedback_Text"]].head(10)
    st.dataframe(smp.rename(columns={"Pos_Cues": "Positive cues", "Neg_Cues": "Negative cues", "Feedback_Text": "Feedback"}),
                 use_container_width=True, hide_index=True)
    audit = exit_.df[exit_.df["Feedback_Text"].str.len() > 0].sample(n=min(50, int((exit_.df["Feedback_Text"].str.len() > 0).sum())), random_state=42)
    audit = audit[["Respondent", "Feedback_Text", "Sentiment"]].rename(columns={"Sentiment": "Lexicon label"})
    audit["Human label (Positive/Neutral/Negative)"] = ""
    st.download_button("Download 50-response audit sample for human annotation (CSV)", audit.to_csv(index=False).encode("utf-8"),
                       "audit_sample.csv", "text/csv")
    justify("Labels come from cue words, not from human annotators. The audit sample lets two annotators label a random subset "
            "so that agreement between the lexicon and human judgment can be reported.")

    st.markdown("#### The five classification algorithms")
    st.dataframe(core.ALGORITHM_NOTES, use_container_width=True, hide_index=True)
    justify("All five algorithms use the same features and the same data. Features: TF-IDF unigrams and bigrams (at most 1,500 "
            "features). Class imbalance is handled with class weights where the algorithm supports them. Each algorithm's "
            "main setting is tuned by grid search inside the training data only. Results are on the next tab.")

# ==============================================================================================
# Objective 4
# ==============================================================================================
if page == PAGES[4]:
    objective(4)
    data = exit_.df[exit_.df["Feedback_Clean"].str.len() > 0][["Feedback_Clean", "Sentiment"]]
    if len(data) < 30 or data["Sentiment"].nunique() < 2 or data["Sentiment"].value_counts().min() < 5:
        warn("Insufficient labeled Exit Survey text to evaluate the five classifiers. At least 30 responses and at least "
             "five responses in each sentiment class are required.")
    else:
        st.markdown(
            "Each algorithm is evaluated by **nested, repeated stratified 5-fold cross-validation (3 repeats = 15 test folds)**: "
            "the grid search for each algorithm runs inside every training fold, and no test fold is used for tuning. A single "
            "stratified 70/30 hold-out split is also reported. A majority-class baseline shows what a model with no skill would score.")
        if st.button("Run or refresh the five-algorithm evaluation", type="primary") or st.session_state.get("eval_ready"):
            st.session_state["eval_ready"] = True
            with st.spinner("Evaluating five algorithms (this can take a few minutes the first time; the result is then cached)…"):
                ev = run_evaluation(tuple(data["Feedback_Clean"]), tuple(data["Sentiment"]))
            cv, hold, classes = ev["cv"], ev["holdout"], ev["classes"]
            best, pars = ev["best"], ev["parsimonious"]
            cc = ev["class_counts"]
            c = st.columns(4)
            with c[0]: kpi(len(data), "Responses used")
            with c[1]: kpi(f"{cc.get('Positive',0)} / {cc.get('Neutral',0)} / {cc.get('Negative',0)}", "Positive / Neutral / Negative")
            with c[2]: kpi(f"{ev['n_splits']}-fold × {ev['n_repeats']}", "Cross-validation")
            with c[3]: kpi(f"{ev['n_train']} / {ev['n_test']}", "Hold-out train / test")

            st.markdown("#### Cross-validated results (primary evidence)")
            show = cv[["Rank", "Model", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "F1 (macro) SD", "p vs best (macro-F1)"]].copy()
            show["Rank"] = show["Rank"].map(lambda v: "" if pd.isna(v) else int(v))
            show["p vs best (macro-F1)"] = show["p vs best (macro-F1)"].map(fmt_p)
            st.dataframe(show.round(3), use_container_width=True, hide_index=True)
            real = cv[cv["Model"].isin(core.MODEL_ORDER)]
            long = pd.concat([cv[["Model", "Accuracy", "Accuracy SD"]].rename(columns={"Accuracy": "Score", "Accuracy SD": "SD"}).assign(Metric="Accuracy"),
                              cv[["Model", "Precision (macro)", "Precision (macro) SD"]].rename(columns={"Precision (macro)": "Score", "Precision (macro) SD": "SD"}).assign(Metric="Macro precision"),
                              cv[["Model", "Recall (macro)", "Recall (macro) SD"]].rename(columns={"Recall (macro)": "Score", "Recall (macro) SD": "SD"}).assign(Metric="Macro recall"),
                              cv[["Model", "F1 (macro)", "F1 (macro) SD"]].rename(columns={"F1 (macro)": "Score", "F1 (macro) SD": "SD"}).assign(Metric="Macro F1")])
            fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", error_y="SD",
                         title="Five-algorithm sentiment classification comparison (mean ± SD over 15 test folds)")
            fig.update_layout(height=450)
            st.plotly_chart(fig, use_container_width=True)

            r0 = real[real["Model"] == best].iloc[0]
            base = cv[cv["Model"] == "Majority-class baseline"].iloc[0]
            not_sig = [m for m in core.MODEL_ORDER if m != best and float(cv.loc[cv["Model"] == m, "p vs best (macro-F1)"].iloc[0]) >= 0.05]
            interp(f"<b>Best-performing algorithm: {best}</b> – highest mean macro-F1 ({r0['F1 (macro)']:.3f}), with accuracy "
                   f"{r0['Accuracy']:.3f}, macro precision {r0['Precision (macro)']:.3f}, and macro recall {r0['Recall (macro)']:.3f}. "
                   f"All five algorithms are far above the majority-class baseline (accuracy {base['Accuracy']:.3f}, macro-F1 {base['F1 (macro)']:.3f}). "
                   + (f"The corrected resampled t-test found no statistically significant difference in macro-F1 between {best} and "
                      f"{', '.join(not_sig)}, so the ranking should be read as a close contest rather than a decisive win."
                      if not_sig else f"{best} is significantly better than every other algorithm."))
            if pars != best:
                st.info(f"One-standard-error rule: {pars} is the simplest algorithm whose macro-F1 is within one standard error "
                        f"({ev['one_se']:.3f}) of {best}, so it is the parsimonious alternative.")
            else:
                st.info(f"One-standard-error rule: no simpler algorithm is within one standard error ({ev['one_se']:.3f}) of {best}, "
                        "so the top-ranked algorithm is also the recommended one.")

            st.markdown("#### 70/30 hold-out results (secondary evidence)")
            hshow = hold[["Rank", "Model", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]]
            st.dataframe(hshow.round(3), use_container_width=True, hide_index=True)
            hb = hold.iloc[0]
            lo, hi = core.wilson_ci(int(round(hb["Accuracy"] * ev["n_test"])), ev["n_test"])
            interp(f"On the single hold-out split of {ev['n_test']} responses the top algorithm is {hb['Model']} "
                   f"(accuracy {hb['Accuracy']:.3f}, 95% CI {lo:.3f}–{hi:.3f}; majority-class accuracy {ev['baseline_holdout_accuracy']:.3f}). "
                   "A single small split changes the order easily, which is why the cross-validated ranking is the primary evidence.")

            st.markdown("#### Confusion matrix")
            pick = st.selectbox("Algorithm", core.MODEL_ORDER, index=core.MODEL_ORDER.index(best), key="cm_model")
            view = st.radio("Matrix based on", ["Cross-validation (all responses, averaged over repeats)", "70/30 hold-out split"], horizontal=True)
            if view.startswith("Cross"):
                cm = ev["pooled_cm"][pick] / ev["n_repeats"]
                txt = np.round(cm, 1)
            else:
                cm = ev["holdout_cm"][pick].astype(float)
                txt = cm.astype(int)
            cmf = px.imshow(cm, text_auto=True if not view.startswith("Cross") else False, aspect="auto", x=classes, y=classes,
                            labels={"x": "Predicted", "y": "Actual", "color": "Count"}, color_continuous_scale="Blues",
                            title=f"Confusion matrix – {pick}")
            if view.startswith("Cross"):
                cmf.update_traces(text=txt, texttemplate="%{text}")
            cmf.update_layout(height=400)
            st.plotly_chart(cmf, use_container_width=True)
            st.dataframe(core.per_class_report(np.asarray(cm), classes).round(3), use_container_width=True, hide_index=True)
            dist = pd.Series(cc)
            if dist.min() / dist.max() < 0.67:
                warn(f"Class distribution is imbalanced ({dict(dist)}). Macro-averaged precision, recall, and F1 are the "
                     "appropriate comparison metrics because accuracy can be inflated by the majority class.")

            st.markdown("#### Why five algorithms are compared")
            n_close = len(not_sig) + 1
            interp(f"The objective calls for a comparison because the best algorithm cannot be known in advance. The comparison "
                   f"shows that {n_close} of the 5 algorithms perform about equally on this corpus, all clearly above the "
                   f"baseline. That is a result: with {len(data)} short, lexicon-labeled responses, the choice of algorithm matters "
                   "less than the quality and size of the labeled data. The practical choice therefore rests on the primary "
                   "ranking, the one-standard-error rule, and the interpretability of the model.")
            justify("Macro-F1 is the primary criterion because it credits Positive, Neutral, and Negative equally. Because the "
                    "labels are generated by the lexicon, scores measure agreement with the lexicon. Human-labeled data would be "
                    "needed to claim accuracy on the true sentiment of students.")
            with st.expander("Selected settings per algorithm (most frequent choice across folds)"):
                rows = []
                for m, lst in ev["chosen_params"].items():
                    rows.append({"Algorithm": m, "Most frequently selected settings": pd.Series(lst).mode().iloc[0]})
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("Press the button to run the evaluation. It is cached afterwards.")

# ==============================================================================================
# Objective 5: patterns, themes, clusters
# ==============================================================================================
if page == PAGES[5]:
    objective(5)
    st.markdown("#### Recurrent themes and issues")
    scope_lab = st.radio("Text analyzed", ["Issue-focused answers (challenges, improvements, recommendations)", "All open-ended answers"],
                         horizontal=True, key="theme_scope")
    scope = "issue" if scope_lab.startswith("Issue") else "all"
    th_e, n_e = core.theme_table(entry_f, scope)
    th_x, n_x = core.theme_table(exit_f, scope)
    th_e["Survey"] = "Entry"; th_x["Survey"] = "Exit"
    th = pd.concat([th_e, th_x])
    fig = px.bar(th, x="% of respondents with text", y="Theme", color="Survey", barmode="group", orientation="h",
                 color_discrete_map=WAVE_COLORS, title="Recurrent themes (percent of respondents with text; a response can mention several themes)")
    fig.update_layout(height=520, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(th_x.drop(columns="Survey").round(1).rename(columns={"Respondents": "Exit respondents"}), use_container_width=True, hide_index=True)
    if len(th_x):
        top = th_x.iloc[0]
        interp(f"In the Exit Survey the most frequent theme is '{top['Theme']}', mentioned by {int(top['Respondents'])} of {n_x} respondents "
               f"with text ({top['% of respondents with text']:.1f}%). The percentage of Negative labels among respondents who "
               "mention a theme shows which themes are linked with more negative feedback.")
    with st.expander("Example comments per theme (Exit Survey)"):
        for theme in th_x["Theme"].head(4):
            st.markdown(f"**{theme}**")
            for ex_ in core.theme_examples(exit_f, theme, scope):
                st.markdown(f"- {ex_[:300]}")
    justify("Themes are found with domain cue terms matched as whole words; each theme is counted once per respondent, so themes "
            "overlap. Theme counts are descriptive and depend on the cue terms chosen.")

    st.markdown("#### Frequent terms and word cloud")
    wave_w = st.radio("Corpus", ["Exit", "Entry"], horizontal=True, key="wc_wave")
    corp = exit_f if wave_w == "Exit" else entry_f
    terms = core.top_terms(corp, 60)
    try:
        from wordcloud import WordCloud
        wc = WordCloud(width=900, height=420, background_color="white", colormap="viridis").generate_from_frequencies(dict(zip(terms["Term"], terms["Frequency"])))
        st.image(wc.to_array(), caption=f"Word cloud of {wave_w} Survey feedback (larger words occur more often)")
    except Exception:  # noqa: BLE001
        st.caption("Install the 'wordcloud' package to display the word cloud; the bar chart below shows the same terms.")
    bar = px.bar(terms.head(25).sort_values("Frequency"), x="Frequency", y="Term", orientation="h", title=f"Top 25 terms – {wave_w} Survey feedback")
    bar.update_layout(height=600)
    st.plotly_chart(bar, use_container_width=True)

    st.markdown("#### Correlations and determinants of satisfaction")
    wsel = st.radio("Respondents included", ["Exit", "Entry", "Both waves"], horizontal=True, key="corr_wave")
    base_df = {"Exit": exit_f, "Entry": entry_f, "Both waves": filtered}[wsel]
    score_cols = list(core.SCORE_LABELS.keys())
    r, rho, n_c = core.correlation_table(base_df, score_cols)
    r_disp = r.rename(index=core.SCORE_LABELS, columns=core.SCORE_LABELS)
    heat = px.imshow(r_disp, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     title=f"Pearson correlation of composite scores ({wsel}, n = {n_c})")
    heat.update_layout(height=440)
    st.plotly_chart(heat, use_container_width=True)
    up = r_disp.where(np.triu(np.ones(r_disp.shape), k=1).astype(bool)).stack()
    if len(up):
        interp(f"Strongest positive pair: {up.idxmax()[0]} and {up.idxmax()[1]} (r = {up.max():.2f}). Strongest negative pair: "
               f"{up.idxmin()[0]} and {up.idxmin()[1]} (r = {up.min():.2f}). Challenge Level is scored so that a higher value "
               "means more frequent difficulty. Correlation does not show cause.")
    det, n_d, r2 = core.determinants_of_satisfaction(base_df)
    if len(det):
        st.markdown(f"**Determinants of Satisfaction** (standardized regression, n = {n_d}, R² = {r2:.2f})")
        d2 = det.copy(); d2["p (Spearman)"] = d2["p (Spearman)"].map(fmt_p)
        st.dataframe(d2.round(3), use_container_width=True, hide_index=True)
        justify("Satisfaction is built from items about the respondent's own experience and expectations, so it overlaps with the "
                "other composites. The coefficients describe association inside this dataset and are not causal effects.")
    if "Quality_Score" in r.index and r.loc["Quality_Score", "Challenge_Score"] > 0.2:
        justify("Challenge Level correlates positively with Service Quality here. That is the opposite of what a real link would "
                "suggest, and it probably reflects a response style in which some respondents answer high on every item (agree scale "
                "and frequency scale alike). Treat the Challenge Level correlations with caution.")

    st.markdown("#### K-Means clustering of respondents")
    cwave = st.radio("Respondents clustered", ["Exit", "Entry", "Both waves"], horizontal=True, key="clu_wave")
    cdf_src = {"Exit": exit_f, "Entry": entry_f, "Both waves": filtered}[cwave]
    ccols = ["Awareness_Score", "Financial_Score", "Quality_Score", "Challenge_Score"]
    sil = core.silhouette_by_k(cdf_src, ccols)
    if len(sil):
        with st.expander("Silhouette score by number of clusters (higher means more distinct clusters)"):
            st.dataframe(sil.round(3), use_container_width=True, hide_index=True)
        k = st.slider("Number of clusters (K-Means)", 2, 6, 3, key="k_slider")
        res = core.cluster_profiles(cdf_src, ccols, k)
        if res is not None:
            cdf, prof, silk = res
            names = core.label_clusters(prof)
            prof.insert(0, "Profile", prof.index.map(names))
            cdf["Profile"] = cdf["Cluster"].map(names)
            fig = px.scatter(cdf, x="Quality_Score", y="Challenge_Score", color="Profile", opacity=0.7,
                             title=f"K-Means clusters (K = {k}) on standardized composites; silhouette = {silk:.2f}")
            fig.update_layout(height=420, xaxis_title="Service Quality", yaxis_title="Challenge Level (higher = more difficulty)")
            st.plotly_chart(fig, use_container_width=True)
            pshow = prof.rename(columns=core.SCORE_LABELS)
            st.dataframe(pshow.round(2), use_container_width=True)
            flagged = [f"{names[i]} (n = {int(prof.loc[i, 'n'])})" for i in prof.index if "verify" in names[i]]
            interp("Profiles are named from the mean awareness, financial-benefit, and quality scores of each cluster; the "
                   "challenge level is shown separately. " +
                   (f"Flagged for checking: {', '.join(flagged)}. Respondents who give the same top or bottom rating to every item may be "
                    "answering without reading the items, so check these records before interpreting them. " if flagged else "") +
                   "Cluster sizes are shown so that very small clusters can be examined before they are interpreted.")
            justify("Clustering is exploratory. Scores are standardized before clustering because the composites have different "
                    "spreads, and the clusters describe patterns in these respondents; they are not fixed student categories.")
    else:
        st.info("Not enough complete records for clustering in the current selection.")

# ==============================================================================================
# Objective 5: decision support
# ==============================================================================================
if page == PAGES[6]:
    objective(5)
    st.markdown("#### Predicted probability of high satisfaction by place of residence")
    wd = st.radio("Respondents included", ["Exit", "Entry", "Both waves"], horizontal=True, key="dec_wave")
    dsrc = {"Exit": exit_f, "Entry": entry_f, "Both waves": filtered}[wd]
    out = core.high_satisfaction_probabilities(dsrc)
    if out is None:
        warn("Insufficient valid records, or too few high-satisfaction and not-high cases, to build the prediction model.")
    else:
        sub, g, rate = out
        gshow = g.rename(columns={"mean_predicted": "Mean predicted probability", "observed_high": "Observed share with high satisfaction", "n": "n"})
        fig = px.bar(gshow, x="Mean predicted probability", y="Place of Residence", orientation="h", text=gshow["n"],
                     color="Mean predicted probability", color_continuous_scale="Teal",
                     title="Mean out-of-fold predicted probability of high satisfaction (labels show n)")
        fig.update_layout(height=380, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(gshow.round(3), use_container_width=True, hide_index=True)
        reliable = gshow[gshow["n"] >= 5]
        if len(reliable):
            low, high = reliable.iloc[0], reliable.iloc[-1]
            interp(f"High satisfaction means a Satisfaction score of 4.0 or higher ({rate*100:.1f}% of the respondents in this view). "
                   f"Among groups with at least 5 respondents, the highest mean predicted probability is {high['Place of Residence']} "
                   f"({high['Mean predicted probability']:.3f}) and the lowest is {low['Place of Residence']} ({low['Mean predicted probability']:.3f}). "
                   "Groups with fewer than 5 respondents are shown but should not be used for decisions.")
        justify("Probabilities come from a logistic model using the awareness, financial-benefit, quality, and challenge scores. "
                "Each respondent is scored by a model that did not see that respondent (cross-validation), so the probabilities "
                "are not inflated by memorization. They are model outputs, not observed satisfaction rates.")
        outcsv = sub[["Respondent", "Survey", "Place of Residence", "Awareness_Score", "Financial_Score", "Quality_Score",
                      "Challenge_Score", "Satisfaction_Score", "P_high"]].rename(columns={"P_high": "Predicted_High_Satisfaction_Probability"})
        st.download_button("Download record-level predictions (CSV)", outcsv.to_csv(index=False).encode("utf-8"),
                           "ra10931_predictions.csv", "text/csv")

    st.markdown("#### Program recommendations derived from the results")
    recs = []
    ex_items = core.item_summary(exit_)
    ex_chal = ex_items[ex_items["Section"].str.startswith("Challenges") & ~ex_items["Item"].str.contains("helped me focus", case=False)]
    top_chal = ex_chal.sort_values("% 4-5", ascending=False).head(3)
    if len(top_chal) and top_chal.iloc[0]["% 4-5"] >= 40:
        recs.append({"Area": "Out-of-pocket and administrative challenges",
                     "Finding": "; ".join(f"{r.Item} ({r['% 4-5']:.1f}%)" for _, r in top_chal.iterrows()),
                     "Recommended action": "Review the adequacy and release of the TES allowance and consider transportation, meal, and project-cost assistance; "
                                           "shorten response times on enrollment and information concerns.",
                     "Suggested owner": "Scholarship / UniFAST focal office; Student Affairs"})
    ths, n_t = core.theme_table(exit_.df, "issue")
    for _, r in ths.head(3).iterrows():
        if r["Respondents"] >= 0.2 * n_t:
            recs.append({"Area": f"Theme: {r['Theme']}",
                         "Finding": f"{int(r['Respondents'])} of {n_t} Exit respondents ({r['% of respondents with text']:.1f}%) mentioned it in issue-focused answers",
                         "Recommended action": "Treat as a priority operational concern; validate with focus-group discussions and office records before changing policy.",
                         "Suggested owner": "Quality Assurance Office; concerned offices"})
    dist = exit_.df["Sentiment"].value_counts(normalize=True)
    neg = dist.get("Negative", 0)
    recs.append({"Area": "Program experience",
                 "Finding": f"{neg*100:.1f}% of Exit feedback is Negative ({'above' if neg > 0.25 else 'below'} the 25% review threshold) and "
                            f"{dist.get('Neutral', 0)*100:.1f}% is Neutral",
                 "Recommended action": "Targeted review of Negative feedback to isolate recurring operational failures." if neg > 0.25
                 else "Sustain current services; follow up Neutral and Negative responses to prevent them from growing.",
                 "Suggested owner": "Quality Assurance Office"})
    sat_mean = exit_.df["Satisfaction_Score"].mean()
    recs.append({"Area": "Satisfaction",
                 "Finding": f"Mean Exit satisfaction {sat_mean:.2f} on the 1–5 scale; {(exit_.df['Satisfaction_Score'] >= 4).mean()*100:.1f}% scored 4.0 or higher",
                 "Recommended action": "Sustain high-rated services; focus improvement on the lowest-rated touchpoints below.",
                 "Suggested owner": "University administrators"})
    q_items = ex_items[ex_items["Section"].str.startswith("Quality")].sort_values("Mean").head(2)
    if len(q_items):
        recs.append({"Area": "Lowest-rated service-quality items",
                     "Finding": "; ".join(f"{r.Item} (mean {r.Mean:.2f})" for _, r in q_items.iterrows()),
                     "Recommended action": "Prioritize these service touchpoints in the next review cycle.",
                     "Suggested owner": "Colleges; library; student support offices"})
    st.dataframe(pd.DataFrame(recs), use_container_width=True, hide_index=True)
    justify("Recommendations are produced only from computed results that cross a stated threshold: 40% of respondents reporting a "
            "challenge frequently, a theme mentioned by at least 20% of respondents with text, or Negative sentiment above 25%. "
            "They are decision-support evidence and should be combined with consultations with students and office records.")
