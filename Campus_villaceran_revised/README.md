# Dashboard: Sentiment Analysis of Student Feedback on FHE and TES at ADSSU

Files
- app.py : Streamlit interface, one tab per study objective
- core.py : data preparation, sentiment labeling, model evaluation, themes, clustering (testable without Streamlit)
- requirements.txt, devcontainer.json

Run: `pip install -r requirements.txt` then `streamlit run app.py`, then upload the Entry and Exit workbooks.

Tabs: Overview and Data Quality | Objective 1 Profile | Objective 2 Perceptions, Gains, Problems |
Objective 3 Sentiment Categorization and Algorithms | Objective 4 Algorithm Evaluation |
Objective 5 Patterns, Themes, Clusters | Objective 5 Decision Support

The five-algorithm evaluation (nested repeated cross-validation) takes a few minutes the first time.
It runs when you press the button and is cached afterwards.
