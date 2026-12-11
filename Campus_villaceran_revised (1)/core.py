"""
core.py - data preparation and analysis logic for the ADSSU RA 10931 (FHE and TES) dashboard.

All data handling, sentiment labeling, model evaluation, and theme extraction live here so that
they can be tested without Streamlit. app.py only presents the results.
"""
import re
import string
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, silhouette_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, train_test_split,
                                     cross_val_predict)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from joblib import Parallel, delayed

SEED = 42

# ----------------------------------------------------------------------------------------------
# 1. Instrument definitions
# ----------------------------------------------------------------------------------------------
# Entry and Exit are different questionnaires. Composite scores are therefore built only from
# matched items: pairs of statements with equivalent meaning and the same response scale in both
# waves. (construct, short label, Entry header text, Exit header text); text is matched as a
# lower-case substring of the column header.
MATCHED_ITEMS = [
    ("Awareness", "Understands the purpose and benefits",
     "i understand the benefits provided under ra 10931", "i clearly understand the purpose and benefits"),
    ("Awareness", "University provides enough information",
     "the university provides sufficient information about ra 10931", "the university effectively communicated information"),
    ("Awareness", "Fee information is clear",
     "information about free tuition and other school fees is easy to understand",
     "implementation of free tuition and other school fees was clearly explained"),
    ("Awareness", "Process of availing the benefits is clear",
     "the process of availing the benefits of ra 10931 is clearly explained",
     "the process of availing the benefits of ra 10931 was manageable"),
    ("Financial Benefit", "Reduced the financial burden on the family",
     "free tuition has reduced the financial burden on my family", "ra 10931 reduced the financial burden on my family"),
    ("Financial Benefit", "Allows focus on studies",
     "free tuition allows me to focus more on my studies", "the program allowed me to focus more on my academic responsibilities"),
    ("Financial Benefit", "Helps the student remain enrolled",
     "helps me remain enrolled at the university", "the program helped me remain enrolled at the university"),
    ("Financial Benefit", "Reduced financial worry",
     "reduced my concerns about paying tuition fees", "reduced my financial stress as a student"),
    ("Financial Benefit", "Greater access to higher education",
     "made higher education more accessible to me", "provided me with greater access to higher education"),
    ("Service Quality", "Quality of instruction maintained",
     "quality instruction despite", "maintained the quality of instruction"),
    ("Service Quality", "Faculty give adequate academic support",
     "faculty members provide adequate academic support", "faculty members provided adequate academic support"),
    ("Service Quality", "Adequate learning facilities and resources",
     "provides adequate learning facilities and resources", "provided adequate learning facilities and resources"),
    ("Service Quality", "Student support services are accessible",
     "student support services are accessible", "student support services were accessible"),
    ("Service Quality", "Offices are responsive to concerns",
     "university personnel are responsive to student concerns", "university offices responded appropriately to my concerns"),
    ("Service Quality", "Adequate guidance on RA 10931",
     "provides adequate guidance regarding available student assistance", "provided adequate guidance regarding ra 10931"),
    ("Challenges", "Difficulty obtaining information",
     "difficulty obtaining information about free tuition", "difficulty obtaining information about ra 10931"),
    ("Challenges", "Confusion about fees covered",
     "confused about which fees are covered", "confusion regarding the coverage of free tuition"),
    ("Challenges", "Delays during enrollment",
     "delays or difficulties during enrollment", "delays during enrollment or other administrative"),
    ("Challenges", "Difficulty communicating with offices",
     "difficulty communicating with university offices", "difficulty communicating with university offices"),
    ("Challenges", "Delays in resolving concerns",
     "delays in receiving responses to my concerns", "delays in resolving my concerns"),
    ("Challenges", "Financial difficulty with expenses not covered",
     "financial difficulties with expenses not covered", "financial difficulties involving expenses not covered"),
    ("Challenges", "Difficulty accessing support services",
     "difficulty accessing student support services", "difficulty accessing student support services"),
    ("Challenges", "Learning resources or facilities",
     "difficulty obtaining adequate learning resources", "challenges related to learning resources or facilities"),
    ("Challenges", "Other challenges",
     "other challenges related to the implementation", "other challenges associated with the implementation"),
    ("Satisfaction", "Satisfied with own experience",
     "my experience in availing free higher education has been satisfactory",
     "overall, i am satisfied with my experience as a beneficiary"),
    ("Satisfaction", "Program meets expectations",
     "benefits provided under ra 10931 meet my expectations", "the free higher education program met my expectations"),
    ("Satisfaction", "Positive effect on college experience",
     "has positively affected my college experience", "positively contributed to my college experience"),
]
CONSTRUCTS = ["Awareness", "Financial Benefit", "Service Quality", "Challenges", "Satisfaction"]
SCORE_COLS = {"Awareness": "Awareness_Score", "Financial Benefit": "Financial_Score",
              "Service Quality": "Quality_Score", "Challenges": "Challenge_Score",
              "Satisfaction": "Satisfaction_Score"}
SCORE_LABELS = {"Awareness_Score": "Awareness", "Financial_Score": "Financial Benefit",
                "Quality_Score": "Service Quality", "Challenge_Score": "Challenge Level",
                "Satisfaction_Score": "Satisfaction"}

PROFILE_HEADERS = {
    "Age": "1. age", "Sex": "2. sex", "Civil Status": "3. civil status",
    "Place of Residence": "4. place of residence", "Type of Residence": "5. type of residence",
    "College": "6. college", "Year Level": "year level", "Student Status": "student status",
    "Awareness Channel": "how did you learn about ra 10931",
    "Expected Graduation Year": "expected graduation year",
    "Years Benefited": "how long have you benefited",
}

# Open-ended questions: (short label, header text, kind). kind "issue" marks answers about
# concerns, challenges, or improvements and is used for the issue-focused theme analysis.
OPEN_QUESTIONS = {
    "Entry": [
        ("Initial experience", "initial experience with the implementation", "general"),
        ("What students like most", "what do you like most", "general"),
        ("Difficulties or concerns", "what difficulties or concerns", "issue"),
        ("Aspects needing improvement", "what aspects of the implementation", "issue"),
        ("Suggestions", "what suggestions can you give", "issue"),
        ("Other challenges (specified)", "please specify other challenges", "issue"),
    ],
    "Exit": [
        ("Overall experience", "looking back at your college experience", "general"),
        ("Most significant benefit", "most significant benefit", "general"),
        ("Effect on continuing and completing college", "affect your ability to continue", "general"),
        ("Challenges or difficulties", "what challenges or difficulties", "issue"),
        ("Recommendations", "what recommendations would you give", "issue"),
        ("Other challenges (specified)", "please specify other challenges", "issue"),
    ],
}

SECTION_NAMES = {
    "Entry": ["Awareness and understanding of RA 10931", "Benefits and implementation",
              "Quality of services and support", "Challenges experienced (frequency)",
              "Overall ratings (frequency scale)"],
    "Exit": ["Understanding, implementation, and outcomes", "Access and financial benefits",
             "Quality of services and support", "Challenges experienced and gains (frequency)",
             "Satisfaction with the program"],
}

# Exit rating questions use verbal scales; they are recoded to 1-5 for description only.
RATING_SCALES = {
    "extent": {"no extent": 1, "slight extent": 2, "moderate extent": 3, "great extent": 4, "very great extent": 5},
    "quality": {"poor": 1, "fair": 2, "good": 3, "very good": 4, "excellent": 5},
    "satisfied": {"very dissatisfied": 1, "dissatisfied": 2, "neutral": 3, "satisfied": 4, "very satisfied": 5},
    "effective": {"not effective": 1, "slightly effective": 2, "moderately effective": 3, "effective": 4, "very effective": 5},
    "likely": {"very unlikely": 1, "unlikely": 2, "neutral": 3, "likely": 4, "very likely": 5},
}
EXIT_RATING_ITEMS = [
    ("Extent RA 10931 helped complete the degree", "to what extent did ra 10931 help", "extent"),
    ("Overall implementation rating", "rate the overall implementation", "quality"),
    ("Satisfaction with the program", "how satisfied are you with the free higher education program", "satisfied"),
    ("Effectiveness in reducing family financial burden", "how effective is ra 10931", "effective"),
    ("Likelihood of recommending the program", "how likely are you to recommend", "likely"),
]

AGE_WHITELIST = ["18–27", "28–37", "38–47"]
RESIDENCE_WHITELIST = ["Agusan del Sur", "Agusan del Norte", "Surigao del Sur", "Surigao del Norte",
                       "Davao de Oro", "Other"]
COLLEGE_RECODE = {"BSIT": "CCIS", "BSIS": "CCIS"}  # program names typed in the college field


# ----------------------------------------------------------------------------------------------
# 2. Text utilities and sentiment lexicon
# ----------------------------------------------------------------------------------------------
def strip_invisible(text):
    if not isinstance(text, str):
        return text
    text = re.sub(r"<br\s*/?>", " ", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t")
    return re.sub(r"\s+", " ", text).strip()


# Cue words named in the study (Table 3.1 of the manuscript).
CORE_POSITIVE = ["helpful", "grateful", "thankful", "beneficial", "good", "excellent"]
CORE_NEGATIVE = ["delay", "problem", "issue", "difficult", "hard", "challenge", "not enough"]

# Extended cues added after reading the corpus. Words that do not carry sentiment in this setting
# (for example "free", "support", "like", "ok", "better") are intentionally excluded because they
# appear in the program name, in neutral requests, or inside other words.
EXT_POSITIVE = [
    "great", "happy", "satisfied", "appreciate", "appreciated", "appreciation", "positive", "love",
    "loved", "easy", "easier", "accessible", "affordable", "meaningful", "worthwhile", "valuable",
    "nice", "perfect", "blessing", "blessed", "thank", "thanks", "convenient", "smooth",
    "sufficient", "adequate", "best", "relief",
    "salamat", "malaking tulong", "nakatulong", "makakatulong", "mabuti", "maganda",
]
EXT_NEGATIVE = [
    "delays", "delayed", "problems", "issues", "difficulty", "difficulties", "challenges",
    "challenging", "insufficient", "inadequate", "struggle", "struggled", "struggling", "concern",
    "concerns", "concerned", "poor", "lacking", "lack", "expensive", "costly", "confused",
    "confusing", "confusion", "unclear", "frustrating", "frustrated", "disappointed", "slow",
    "late", "limited", "worry", "worried", "stress", "stressful", "unfair",
    "kulang", "mahal", "mahirap", "problema", "hindi sapat",
]
NEGATORS = {"not", "no", "never", "without", "hardly", "cannot", "cant", "dont", "didnt", "doesnt",
            "wasnt", "isnt", "arent", "wont", "hindi", "walang"}
PHRASES_POS = ["malaking tulong"]
PHRASES_NEG = ["not enough", "hindi sapat"]
NO_CUE_ANSWERS = {"n/a", "na", "none", "nothing", "no", "wala", "n.a."}


def _tokens(text):
    t = text.lower().replace("’", "'")
    for p in PHRASES_POS + PHRASES_NEG:
        t = t.replace(p, p.replace(" ", "_"))
    t = re.sub(r"(\w)'(\w)", r"\1\2", t)  # don't -> dont
    return re.findall(r"[a-z_/]+", t)


_POS = set(w for w in CORE_POSITIVE + EXT_POSITIVE if " " not in w) | {p.replace(" ", "_") for p in PHRASES_POS}
_NEG = set(w for w in CORE_NEGATIVE + EXT_NEGATIVE if " " not in w) | {p.replace(" ", "_") for p in PHRASES_NEG}
# core cues are matched with simple inflection (delay -> delays, problem -> problems, ...)
for _w in CORE_POSITIVE + CORE_NEGATIVE:
    if " " not in _w:
        (_POS if _w in CORE_POSITIVE else _NEG).update({_w, _w + "s", _w + "es"})
_NEG -= {"hards", "goods"}
_POS -= {"goods"}
_STEMS_NEG = ("frustrat", "disappoint", "difficult")
_STEMS_POS = ("grateful", "thankful", "benefici", "apprecia")


def cue_counts(text):
    """Return (positive_count, negative_count) for one text using whole-word cues and negation."""
    if not isinstance(text, str) or not text.strip():
        return 0, 0
    toks = _tokens(text)
    pos = neg = 0
    for i, w in enumerate(toks):
        is_pos = w in _POS or w.startswith(_STEMS_POS)
        is_neg = w in _NEG or w.startswith(_STEMS_NEG)
        if not (is_pos or is_neg):
            continue
        negated = any(t in NEGATORS for t in toks[max(0, i - 2):i]) and not w.startswith("not_")
        if w in {"no", "none"}:
            continue
        if is_pos:
            if negated:
                neg += 1
            else:
                pos += 1
        else:
            if negated:   # "no problem", "not difficult"
                pos += 1
            else:
                neg += 1
    return pos, neg


def label_sentiment(text):
    """Positive when positive cues outnumber negative cues, Negative when the reverse, else Neutral."""
    p, n = cue_counts(text)
    if p > n:
        return "Positive"
    if n > p:
        return "Negative"
    return "Neutral"


_KEEP_STOP = {"not", "no", "nor", "never", "none", "without", "cannot", "enough", "very", "too", "less", "more", "few", "hardly"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - _KEEP_STOP


def normalize_text(text):
    """Lower-case, remove punctuation, drop stop words (negations are kept)."""
    if not isinstance(text, str):
        return ""
    t = strip_invisible(text).lower().replace("'", "")
    t = t.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    return " ".join(w for w in t.split() if len(w) > 1 and w not in STOP_WORDS)


def lexicon_table():
    rows = []
    for w in CORE_POSITIVE:
        rows.append(("Positive", w, "Named in the study (Table 3.1)"))
    for w in CORE_NEGATIVE:
        rows.append(("Negative", w, "Named in the study (Table 3.1)"))
    for w in sorted(set(EXT_POSITIVE) - set(CORE_POSITIVE)):
        rows.append(("Positive", w, "Extended cue"))
    for w in sorted(set(EXT_NEGATIVE) - set(CORE_NEGATIVE)):
        rows.append(("Negative", w, "Extended cue"))
    return pd.DataFrame(rows, columns=["Polarity", "Cue word or phrase", "Source"])


# ----------------------------------------------------------------------------------------------
# 3. Survey loading and preprocessing
# ----------------------------------------------------------------------------------------------
def _find_col(columns_lower, needle):
    hits = [i for i, c in enumerate(columns_lower) if needle in c]
    return hits[0] if len(hits) >= 1 else None


def _lead_digit(v):
    if not isinstance(v, str):
        return np.nan
    m = re.match(r"\s*([1-5])\s*-", v)
    return float(m.group(1)) if m else np.nan


def _rating_value(v, scale):
    if not isinstance(v, str):
        return np.nan
    return RATING_SCALES[scale].get(v.strip().lower(), np.nan)


def _short(label, n=95):
    label = re.sub(r"^\s*\d+[a-z]?\.\s*", "", label).strip()
    return label if len(label) <= n else label[: n - 1] + "…"


class Survey:
    """Cleaned survey wave."""

    def __init__(self, label):
        self.label = label
        self.df = None            # respondent level table
        self.likert = None        # numeric Likert-type items (columns = short item labels)
        self.sections = []        # [(section name, [item labels])]
        self.ratings = None       # Exit verbal rating items recoded 1-5
        self.text = None          # open-ended answers (columns = short question labels)
        self.text_kind = {}       # question label -> general / issue
        self.report = {}
        self.warnings = []


def prep_survey(raw, label):
    sv = Survey(label)
    df = raw.copy()
    df.columns = [strip_invisible(str(c)) for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].apply(strip_invisible)
    rep = {"survey": label, "raw": len(df)}
    key_cols = [c for c in df.columns if c.lower() != "timestamp"]
    rep["duplicates"] = int(df.duplicated(subset=key_cols).sum())
    df = df.drop_duplicates(subset=key_cols).reset_index(drop=True)
    low = [c.lower() for c in df.columns]

    # ---- Likert-type items: digit-prefixed answers such as "4 - Agree"
    likert_idx = []
    for i, c in enumerate(df.columns):
        s = df[c].dropna()
        if len(s) and s.astype(str).str.match(r"^\s*[1-5]\s*-").mean() > 0.8:
            likert_idx.append(i)
    num = pd.DataFrame({df.columns[i]: df.iloc[:, i].apply(_lead_digit) for i in likert_idx})
    # sections: a new section starts when the item number restarts
    sections, cur, last = [], [], 0
    for i in likert_idx:
        m = re.match(r"\s*(\d+)\.", df.columns[i])
        n = int(m.group(1)) if m else last + 1
        if cur and n <= last:
            sections.append(cur); cur = []
        cur.append(df.columns[i]); last = n
    if cur:
        sections.append(cur)
    names = SECTION_NAMES[label]
    sv.sections = [(names[k] if k < len(names) else f"Section {k+1}", s) for k, s in enumerate(sections)]
    if len(sections) != len(names):
        sv.warnings.append(f"{label}: found {len(sections)} Likert sections, expected {len(names)}.")

    # ---- drop respondents with no Likert answer at all
    if len(num.columns):
        drop = num.isna().all(axis=1)
    else:
        drop = pd.Series(False, index=df.index)
    rep["dropped_all_likert"] = int(drop.sum())
    keep = ~drop
    df = df.loc[keep].reset_index(drop=True)
    num = num.loc[keep].reset_index(drop=True)
    raw_cols = list(num.columns)
    seen = Counter(); unique = []
    for c in raw_cols:
        sh = _short(c); seen[sh] += 1
        unique.append(sh if seen[sh] == 1 else f"{sh} ({seen[sh]})")
    rename = dict(zip(raw_cols, unique))
    num.columns = unique
    sv.sections = [(nm, [rename[c] for c in items]) for nm, items in sv.sections]
    sv.likert = num

    # ---- matched composite scores
    low = [c.lower() for c in df.columns]
    item_cols = {}
    for construct, short, e_txt, x_txt in MATCHED_ITEMS:
        needle = e_txt if label == "Entry" else x_txt
        idx = _find_col(low, needle)
        if idx is None:
            sv.warnings.append(f"{label}: matched item not found - {short}")
            continue
        item_cols.setdefault(construct, []).append(df.columns[idx])
    vals = {c: df[c].apply(_lead_digit) for cols_ in item_cols.values() for c in cols_}
    for construct, col in SCORE_COLS.items():
        cs = item_cols.get(construct, [])
        df[col] = pd.DataFrame({c: vals[c] for c in cs}).mean(axis=1) if cs else np.nan
    sv.matched_cols = item_cols

    # ---- profile fields
    for name, needle in PROFILE_HEADERS.items():
        idx = _find_col([c.lower() for c in df.columns], needle)
        df[name] = df.iloc[:, idx] if idx is not None else np.nan
    df["Age"] = df["Age"].where(df["Age"].isin(AGE_WHITELIST), np.nan)
    df["Place of Residence"] = df["Place of Residence"].where(
        df["Place of Residence"].isin(RESIDENCE_WHITELIST), "Other")
    df["College"] = df["College"].astype(str).str.strip().str.upper().replace({"NAN": np.nan})
    df["College"] = df["College"].replace(COLLEGE_RECODE)
    if label == "Exit":
        yrs = pd.to_numeric(df["Years Benefited"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
        df["Years Benefited"] = yrs.apply(lambda v: f"{int(v)} years" if pd.notna(v) else np.nan)
        gy = pd.to_numeric(df["Expected Graduation Year"].astype(str).str.extract(r"(20\d\d)")[0], errors="coerce")
        df["Expected Graduation Year"] = gy.apply(lambda v: str(int(v)) if pd.notna(v) else np.nan)

    # ---- Exit rating items (verbal scales) and overall rating
    low = [c.lower() for c in df.columns]
    rat = {}
    for name, needle, scale in EXIT_RATING_ITEMS if label == "Exit" else []:
        idx = _find_col(low, needle)
        if idx is not None:
            rat[name] = df.iloc[:, idx].apply(lambda v, s=scale: _rating_value(v, s))
    sv.ratings = pd.DataFrame(rat) if rat else pd.DataFrame(index=df.index)
    if label == "Exit" and "Overall implementation rating" in sv.ratings:
        df["Overall_Rating"] = sv.ratings["Overall implementation rating"]
    else:
        df["Overall_Rating"] = np.nan

    # ---- open-ended text
    low = [c.lower() for c in df.columns]
    texts, kinds = {}, {}
    for q_label, needle, kind in OPEN_QUESTIONS[label]:
        idx = _find_col(low, needle)
        if idx is None:
            sv.warnings.append(f"{label}: open-ended question not found - {q_label}")
            continue
        s = df.iloc[:, idx].fillna("").astype(str).str.strip()
        s = s.where(~s.str.lower().isin(["nan"]), "")
        texts[q_label] = s
        kinds[q_label] = kind
    sv.text = pd.DataFrame(texts)
    sv.text_kind = kinds
    meaningful = lambda s: s.where(~s.str.lower().str.strip(" .").isin(NO_CUE_ANSWERS), "")
    all_text = sv.text.apply(meaningful).agg(" ".join, axis=1).str.replace(r"\s+", " ", regex=True).str.strip()
    issue_cols = [q for q, k in kinds.items() if k == "issue"]
    issue_text = sv.text[issue_cols].apply(meaningful).agg(" ".join, axis=1).str.replace(r"\s+", " ", regex=True).str.strip()
    df["Feedback_Text"] = all_text
    df["Issue_Text"] = issue_text
    df["Feedback_Clean"] = all_text.apply(normalize_text)
    pc = all_text.apply(cue_counts)
    df["Pos_Cues"] = [p for p, n in pc]
    df["Neg_Cues"] = [n for p, n in pc]
    df["Sentiment"] = all_text.apply(label_sentiment)
    df["Survey"] = label
    df["Respondent"] = [f"{label[0]}{i+1:03d}" for i in range(len(df))]

    sv.df = df
    rep["final"] = len(df)
    rep["retention"] = len(df) / max(rep["raw"], 1)
    rep["text_respondents"] = int((all_text.str.len() > 0).sum())
    rep["blank_text"] = int((all_text.str.len() == 0).sum())
    rep["invalid_age"] = int(df["Age"].isna().sum())
    sv.report = rep
    return sv


# ----------------------------------------------------------------------------------------------
# 4. Wave comparison (Objective 2)
# ----------------------------------------------------------------------------------------------
def cohens_d(a, b):
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (b.mean() - a.mean()) / sp if sp > 0 else np.nan


def wave_comparison(entry, exit_):
    """Entry vs Exit means for the five constructs (independent groups)."""
    rows = []
    for col, name in SCORE_LABELS.items():
        a, b = entry[col].dropna(), exit_[col].dropna()
        if len(a) < 2 or len(b) < 2:
            continue
        t = stats.ttest_ind(b, a, equal_var=False)
        u = stats.mannwhitneyu(b, a, alternative="two-sided")
        rows.append({"Construct": name, "Entry mean": a.mean(), "Exit mean": b.mean(),
                     "Difference (Exit - Entry)": b.mean() - a.mean(), "Cohen's d": cohens_d(a, b),
                     "p (Welch t)": t.pvalue, "p (Mann-Whitney)": u.pvalue,
                     "n Entry": len(a), "n Exit": len(b)})
    return pd.DataFrame(rows)


def matched_item_table(entry_sv, exit_sv):
    rows = []
    for construct, short, e_txt, x_txt in MATCHED_ITEMS:
        ec = _find_col([c.lower() for c in entry_sv.df.columns], e_txt)
        xc = _find_col([c.lower() for c in exit_sv.df.columns], x_txt)
        if ec is None or xc is None:
            continue
        a = entry_sv.df.iloc[:, ec].apply(_lead_digit).dropna()
        b = exit_sv.df.iloc[:, xc].apply(_lead_digit).dropna()
        rows.append({"Construct": construct, "Item": short, "Entry mean": a.mean(), "Exit mean": b.mean(),
                     "Difference": b.mean() - a.mean(),
                     "Entry % agree/frequent (4-5)": (a >= 4).mean() * 100,
                     "Exit % agree/frequent (4-5)": (b >= 4).mean() * 100})
    return pd.DataFrame(rows)


def item_summary(sv):
    """Mean and top-box (4-5) percentage of every Likert-type item of a wave, grouped by section."""
    rows = []
    for sec, items in sv.sections:
        for it in items:
            s = sv.likert[it].dropna()
            rows.append({"Section": sec, "Item": it, "Mean": s.mean(), "% 4-5": (s >= 4).mean() * 100,
                         "% 1-2": (s <= 2).mean() * 100, "n": len(s)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# 5. Themes (Objective 5)
# ----------------------------------------------------------------------------------------------
THEMES = {
    "Transportation and daily expenses": r"\b(?:transport\w*|fares?|commut\w*|food|meals?|daily|boarding|lodging|dorm\w*|rent|pamasahe|baon|allowance for)\b",
    "School supplies, projects, and requirements": r"\b(?:suppl(?:y|ies)|projects?|printing|materials?|uniforms?|school requirements|course requirements|thesis|field ?work|field trips?|school activities|extra money)\b",
    "Allowance, stipend, and TES release": r"\b(?:allowances?|stipends?|tes|subsid\w+|released?|payouts?|cash assistance)\b",
    "Information and communication": r"\b(?:information|inform\w*|orientations?|announce\w*|updates?|updated|clear\w*|explain\w*|guidelines?|communicat\w*|awareness|guidance)\b",
    "Facilities, internet, and learning resources": r"\b(?:facilit\w+|internet|wi-?fi|librar\w+|laborator\w+|equipment|computers?|classrooms?|learning resources?)\b",
    "Staff, offices, and processing": r"\b(?:staff|personnel|offices?|respons\w+|process\w*|enrollment|registration|queue|long lines?|faster|quickly|efficient\w*)\b",
    "Request for more financial support": r"\b(?:financial (?:support|assistance|aid|help)|additional (?:support|assistance)|more (?:support|assistance|allowance)|support for students|school expenses|other school needs)\b",
    "Continuation of the program": r"\b(?:program continues?|continue (?:the|this) program|continue providing|sustain\w*|expand\w*|continue to support)\b",
}


def theme_table(df, scope="issue"):
    col = "Issue_Text" if scope == "issue" else "Feedback_Text"
    txt = df[col].str.lower()
    base = txt.str.len() > 0
    rows = []
    for theme, rx in THEMES.items():
        hit = txt.str.contains(rx, regex=True) & base
        n = int(hit.sum())
        neg_share = (df.loc[hit, "Sentiment"] == "Negative").mean() * 100 if n else np.nan
        rows.append({"Theme": theme, "Respondents": n, "% of respondents with text": n / max(int(base.sum()), 1) * 100,
                     "% Negative among those": neg_share})
    return pd.DataFrame(rows).sort_values("Respondents", ascending=False).reset_index(drop=True), int(base.sum())


def theme_examples(df, theme, scope="issue", k=3):
    col = "Issue_Text" if scope == "issue" else "Feedback_Text"
    txt = df[col]
    hit = txt.str.lower().str.contains(THEMES[theme], regex=True) & (txt.str.len() > 0)
    return txt[hit].drop_duplicates().head(k).tolist()


def top_terms(df, n=25, scope="all"):
    s = df["Feedback_Clean"] if scope == "all" else df["Issue_Text"].apply(normalize_text)
    c = Counter(w for t in s for w in t.split())
    return pd.DataFrame(c.most_common(n), columns=["Term", "Frequency"])


# ----------------------------------------------------------------------------------------------
# 6. Sentiment classifiers (Objectives 3 and 4)
# ----------------------------------------------------------------------------------------------
class BalancedGB(GradientBoostingClassifier):
    """Gradient Boosting with class-balanced sample weights (the sklearn class has no class_weight)."""

    def fit(self, X, y, sample_weight=None):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def _tfidf():
    return TfidfVectorizer(max_features=1500, ngram_range=(1, 2))


def model_specs():
    """name -> (pipeline, parameter grid searched inside the training data only)."""
    return {
        "Logistic Regression": (
            Pipeline([("tfidf", _tfidf()), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
            {"clf__C": [1, 10, 30]}),
        "Multinomial Naive Bayes": (
            Pipeline([("tfidf", _tfidf()), ("clf", MultinomialNB())]),
            {"clf__alpha": [0.1, 0.5, 1.0]}),
        "Linear SVM": (
            Pipeline([("tfidf", _tfidf()), ("clf", LinearSVC(max_iter=10000, class_weight="balanced"))]),
            {"clf__C": [0.3, 1, 10]}),
        "Random Forest": (
            Pipeline([("tfidf", _tfidf()), ("clf", RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=1))]),
            {"clf__max_depth": [None, 10]}),
        "Gradient Boosting": (
            Pipeline([("tfidf", _tfidf()), ("clf", BalancedGB(random_state=SEED))]),
            {"clf__n_estimators": [60, 120], "clf__max_depth": [2, 3], "clf__learning_rate": [0.1]}),
    }


MODEL_ORDER = list(model_specs().keys())
ALGORITHM_NOTES = pd.DataFrame([
    ("Logistic Regression", "Weights each TF-IDF term and converts the weighted sum into class probabilities.",
     "Simple, fast, interpretable baseline for text."),
    ("Multinomial Naive Bayes", "Applies Bayes' theorem to term frequencies, assuming terms occur independently.",
     "Very efficient on small text sets; strong when classes differ in vocabulary."),
    ("Linear SVM", "Finds the widest-margin boundary between classes in the high-dimensional term space.",
     "Usually strong for sparse, high-dimensional text features."),
    ("Random Forest", "Averages many decision trees built on random parts of the data and terms.",
     "Handles non-linear term interactions and reduces overfitting."),
    ("Gradient Boosting", "Builds shallow trees one after another, each correcting the errors of the previous ones.",
     "Often accurate on small data, but sensitive to noise and slower to train."),
], columns=["Algorithm", "How it classifies feedback", "Why it was included"])


def _scores(y_true, y_pred):
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "Precision (macro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "Recall (macro)": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "F1 (macro)": f1_score(y_true, y_pred, average="macro", zero_division=0)}


def _fit_tuned(pipe, grid, X, y, inner_splits=3):
    min_class = y.value_counts().min()
    k = int(max(2, min(inner_splits, min_class)))
    gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=StratifiedKFold(k, shuffle=True, random_state=SEED), n_jobs=1)
    gs.fit(X, y)
    return gs


def evaluate_models(texts, labels, n_splits=5, n_repeats=3):
    """
    Compare the five classifiers on the same data.

    Primary evidence: nested, repeated stratified cross-validation (the grid search for each
    classifier runs inside every training fold, so no test fold is used for tuning).
    Secondary evidence: one stratified 70/30 hold-out split (as in the manuscript).
    """
    X = pd.Series(list(texts)).reset_index(drop=True)
    y = pd.Series(list(labels)).reset_index(drop=True)
    classes = ["Negative", "Neutral", "Positive"]
    classes = [c for c in classes if c in set(y)]
    min_class = int(y.value_counts().min())
    n_splits = int(max(2, min(n_splits, min_class)))
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    folds = list(rskf.split(X, y))
    specs = model_specs()
    fold_scores = {m: [] for m in list(specs) + ["Majority-class baseline"]}
    pooled = {m: np.zeros((len(classes), len(classes))) for m in fold_scores}
    chosen = {m: [] for m in specs}
    def run_fold(tr, te):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        res = {}
        for name, (pipe, grid) in specs.items():
            gs = _fit_tuned(pipe, grid, Xtr, ytr)
            pred = gs.predict(Xte)
            res[name] = (_scores(yte, pred), confusion_matrix(yte, pred, labels=classes), str(gs.best_params_))
        base = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
        pred = base.predict(Xte)
        res["Majority-class baseline"] = (_scores(yte, pred), confusion_matrix(yte, pred, labels=classes), "")
        return res

    results = Parallel(n_jobs=-1)(delayed(run_fold)(tr, te) for tr, te in folds)
    for res in results:
        for name, (sc, cm, prm) in res.items():
            fold_scores[name].append(sc)
            pooled[name] += cm
            if name in chosen:
                chosen[name].append(prm)

    metrics = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
    rows = []
    for m, lst in fold_scores.items():
        df = pd.DataFrame(lst)
        row = {"Model": m}
        for k in metrics:
            row[k] = df[k].mean(); row[k + " SD"] = df[k].std(ddof=1)
        rows.append(row)
    cv = pd.DataFrame(rows)

    # corrected resampled t-test (Nadeau & Bengio, 2003) of each model against the best macro-F1
    k_folds = len(folds)
    n_test_over_train = (len(X) / n_splits) / (len(X) - len(X) / n_splits)
    real = cv[cv["Model"].isin(specs)].sort_values(["F1 (macro)", "Accuracy"], ascending=False)
    best = real.iloc[0]["Model"]
    bf = np.array([d["F1 (macro)"] for d in fold_scores[best]])
    pvals = {}
    for m in specs:
        if m == best:
            pvals[m] = np.nan; continue
        diff = bf - np.array([d["F1 (macro)"] for d in fold_scores[m]])
        var = diff.var(ddof=1)
        if var <= 1e-12:
            pvals[m] = 1.0; continue
        t = diff.mean() / np.sqrt((1 / k_folds + n_test_over_train) * var)
        pvals[m] = float(2 * stats.t.sf(abs(t), k_folds - 1))
    cv["p vs best (macro-F1)"] = cv["Model"].map(pvals)
    cv = cv.sort_values(["F1 (macro)", "Accuracy"], ascending=False).reset_index(drop=True)
    cv["Rank"] = [i + 1 if m in specs else np.nan for i, m in enumerate(cv["Model"])]
    # rank only the real models
    cv.loc[cv["Model"].isin(specs), "Rank"] = range(1, len(specs) + 1)

    # one-standard-error rule: the simplest model whose mean macro-F1 is within one standard error of the best
    best_row = real.iloc[0]
    se = best_row["F1 (macro) SD"] / np.sqrt(k_folds)
    complexity = ["Logistic Regression", "Multinomial Naive Bayes", "Linear SVM", "Random Forest", "Gradient Boosting"]
    within = [m for m in complexity if float(cv.loc[cv["Model"] == m, "F1 (macro)"].iloc[0]) >= best_row["F1 (macro)"] - se]
    parsimonious = within[0]

    # hold-out split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
    hold_rows, hold_cm, hold_pred = [], {}, {}
    for name, (pipe, grid) in specs.items():
        gs = _fit_tuned(pipe, grid, Xtr, ytr)
        pred = gs.predict(Xte)
        r = {"Model": name}; r.update(_scores(yte, pred)); hold_rows.append(r)
        hold_cm[name] = confusion_matrix(yte, pred, labels=classes)
        hold_pred[name] = (gs.best_params_, pred)
    hold = pd.DataFrame(hold_rows).sort_values(["F1 (macro)", "Accuracy"], ascending=False).reset_index(drop=True)
    hold["Rank"] = range(1, len(hold) + 1)
    base_acc = float((yte == y.value_counts().idxmax()).mean())
    out = {"cv": cv, "holdout": hold, "best": best, "parsimonious": parsimonious, "one_se": float(se), "classes": classes, "pooled_cm": pooled,
           "n_repeats": n_repeats, "n_splits": n_splits, "holdout_cm": hold_cm,
           "holdout_support": yte.value_counts().reindex(classes).fillna(0).astype(int).to_dict(),
           "n_train": len(ytr), "n_test": len(yte), "baseline_holdout_accuracy": base_acc,
           "chosen_params": chosen, "class_counts": y.value_counts().reindex(classes).to_dict(),
           "fold_scores": fold_scores}
    return out


def per_class_report(cm, classes):
    rows = []
    for i, c in enumerate(classes):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"Class": c, "Precision": p, "Recall": r, "F1": f, "Support": int(cm[i, :].sum())})
    return pd.DataFrame(rows)


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


# ----------------------------------------------------------------------------------------------
# 7. Patterns and decision support (Objective 5)
# ----------------------------------------------------------------------------------------------
def correlation_table(df, cols):
    sub = df[cols].dropna()
    r = sub.corr(method="pearson")
    rho = sub.corr(method="spearman")
    return r, rho, len(sub)


def determinants_of_satisfaction(df):
    """Standardized regression coefficients of Satisfaction on the other four composites."""
    preds = ["Awareness_Score", "Financial_Score", "Quality_Score", "Challenge_Score"]
    sub = df[preds + ["Satisfaction_Score"]].dropna()
    if len(sub) < 20 or sub["Satisfaction_Score"].std() == 0:
        return pd.DataFrame(), len(sub), np.nan
    Xz = (sub[preds] - sub[preds].mean()) / sub[preds].std(ddof=0).replace(0, np.nan)
    yz = (sub["Satisfaction_Score"] - sub["Satisfaction_Score"].mean()) / sub["Satisfaction_Score"].std(ddof=0)
    Xz = Xz.fillna(0)
    A = np.column_stack([np.ones(len(Xz)), Xz.values])
    beta, *_ = np.linalg.lstsq(A, yz.values, rcond=None)
    pred = A @ beta
    r2 = 1 - ((yz - pred) ** 2).sum() / ((yz - yz.mean()) ** 2).sum()
    rows = []
    for p, b in zip(preds, beta[1:]):
        rho = stats.spearmanr(sub[p], sub["Satisfaction_Score"])
        rows.append({"Predictor": SCORE_LABELS[p], "Standardized beta": b,
                     "Spearman rho with Satisfaction": rho.statistic, "p (Spearman)": rho.pvalue})
    return pd.DataFrame(rows).sort_values("Standardized beta", key=abs, ascending=False), len(sub), r2


def cluster_profiles(df, cols, k):
    X = df[cols].dropna()
    if len(X) < k + 2:
        return None
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(Xs)
    out = X.copy(); out["Cluster"] = km.labels_
    prof = out.groupby("Cluster")[cols].mean()
    prof.insert(0, "n", out.groupby("Cluster").size())
    prof.insert(1, "% of respondents", prof["n"] / len(out) * 100)
    sil = silhouette_score(Xs, km.labels_) if len(set(km.labels_)) > 1 else np.nan
    return out, prof, sil


def silhouette_by_k(df, cols, ks=range(2, 7)):
    X = df[cols].dropna()
    if len(X) < 10:
        return pd.DataFrame()
    Xs = StandardScaler().fit_transform(X)
    rows = []
    for k in ks:
        if len(X) <= k:
            continue
        lab = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(Xs)
        rows.append({"K": k, "Silhouette": silhouette_score(Xs, lab)})
    return pd.DataFrame(rows)


def label_clusters(prof):
    """
    Plain-language labels based on the awareness, financial-benefit, and quality means of each cluster.
    A cluster whose three means all sit at the top (or bottom) of the scale is flagged as uniform answering.
    """
    cols = [c for c in ["Awareness_Score", "Financial_Score", "Quality_Score"] if c in prof.columns]
    labels, rest = {}, {}
    for idx, row in prof[cols].iterrows():
        if (row >= 4.95).all():
            labels[idx] = "Uniform top ratings (verify)"
        elif (row <= 1.05).all():
            labels[idx] = "Uniform lowest ratings (verify)"
        else:
            rest[idx] = row.mean()
    order = sorted(rest, key=rest.get)
    for rank, idx in enumerate(order):
        if len(order) == 1:
            labels[idx] = "Moderate ratings"
        elif rank == 0:
            labels[idx] = "Lower ratings"
        elif rank == len(order) - 1:
            labels[idx] = "Higher ratings"
        else:
            labels[idx] = "Moderate ratings" if len(order) == 3 else f"Intermediate ratings {rank}"
    return labels


def high_satisfaction_probabilities(df, group_col="Place of Residence", threshold=4.0, min_n=5):
    """
    Out-of-fold probability that a respondent has high satisfaction (Satisfaction composite >= 4),
    predicted from awareness, financial benefit, quality, and challenge scores. Out-of-fold
    predictions are used so that no respondent is scored by a model that was trained on them.
    """
    feats = ["Awareness_Score", "Financial_Score", "Quality_Score", "Challenge_Score"]
    sub = df[feats + ["Satisfaction_Score", group_col, "Survey", "Respondent"]].dropna().copy()
    y = (sub["Satisfaction_Score"] >= threshold).astype(int)
    if y.nunique() < 2 or y.value_counts().min() < 5 or len(sub) < 20:
        return None
    k = int(min(5, y.value_counts().min()))
    model = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    prob = cross_val_predict(model, sub[feats], y, cv=StratifiedKFold(k, shuffle=True, random_state=SEED),
                             method="predict_proba")[:, 1]
    sub["P_high"] = prob
    sub["High_actual"] = y
    g = sub.groupby(group_col).agg(n=("P_high", "size"), mean_predicted=("P_high", "mean"),
                                   observed_high=("High_actual", "mean")).reset_index()
    g["Reliable (n >= %d)" % min_n] = g["n"] >= min_n
    return sub, g.sort_values("mean_predicted"), float(y.mean())
