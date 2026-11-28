# 🎯 Resume Analyzer & Talent Intelligence Platform

An end-to-end portfolio project showcasing **Python**, **SQL**, **AI / Machine Learning**, **Data Science**, and **Data Analytics** in one cohesive application.

## Why This Project Stands Out
Instead of being a thin "upload PDF + prompt LLM" wrapper, this system combines:
1. **Python ETL & Ingestion (`src/ingestion/`, `src/nlp/`):** Extracts text from PDF, DOCX, and TXT/MD resumes; segments sections; normalizes ~75+ core skills across Data/AI/Python/SQL; estimates years of experience; and audits bullet points for quantified impact metrics (`%`, `$`, multipliers, volumes).
2. **Relational SQL Warehouse (`src/db/`):** Normalizes resumes, job descriptions, skills, and evaluations in SQLite (PostgreSQL-ready DDL), with analytical views powered by **CTEs, Window Functions (`DENSE_RANK()`, `PERCENT_RANK()`), and Cohort Aggregations**.
3. **Machine Learning & Data Science (`src/ml/`, `notebooks/`):**
   - **TF-IDF Cosine Similarity** baseline vs. **Dense Semantic Similarity** (`gemini-embedding-001` with offline `TruncatedSVD` LSA fallback).
   - **Supervised Role Classifier** (`TfidfVectorizer` + `LogisticRegression`, 5-fold cross-validated & persisted with `joblib`).
   - **5-Dimension Composite Fit Score** combining semantic match, weighted skill coverage (required `2x`, preferred `1x`), experience fit, quantified impact density, and ATS completeness.
4. **Generative AI Career Coach (`src/ai/coach.py`):** Uses the **Google GenAI Interactions API** (`google-genai`, model `gemini-4-hydrogen`) with strict Pydantic JSON schema output to generate tailored STAR bullet rewrites, upskilling plans, and interview prep questions—with a deterministic offline fallback if no API key is present.
5. **Interactive BI Dashboard & FastAPI Service (`app/main.py`, `src/api.py`):** 4-tab Streamlit + Plotly dashboard featuring Resume Analyzer, SQL-driven Market Analytics, a Live Read-Only SQL Explorer, and ML/DS Benchmarks.

---

## Project Structure

```text
my-resume-analyzer/
├── app/
│   ├── main.py                      # 4-tab Streamlit & Plotly BI Dashboard
│   └── components/charts.py         # Gauge, Radar, Skill Gap, Confusion Matrix charts
├── src/
│   ├── config.py                    # Settings, paths, scoring weights (.env loaded)
│   ├── api.py                       # FastAPI REST microservice
│   ├── ingestion/                   # PDF/DOCX/TXT parser & text cleaner
│   ├── nlp/                         # Skill taxonomy, experience & impact extractor
│   ├── ml/                          # Embeddings, composite scorer, role classifier
│   ├── ai/coach.py                  # Gemini Interactions API structured coach
│   └── db/                          # schema.sql, analytics_views.sql, repository.py
├── data/
│   ├── sample_resumes/              # Sample resumes (DA, DS, MLE, Python Dev)
│   ├── sample_jds/                  # Sample job descriptions
│   └── seed_db.py                   # Seeds realistic cohort data & trains classifier
├── notebooks/
│   └── 01_model_evaluation.ipynb    # Offline Data Science analysis & model benchmarking
├── tests/                           # Pytest unit & integration tests
├── .env.example                     # Copy to .env and add GEMINI_API_KEY
└── requirements.txt
```

---

## Quickstart

### 1. Environment Variables
Copy `.env.example` to `.env` and set your Gemini API key (`.env` is gitignored so your secret is never committed):
```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-4-hydrogen
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Seed the SQLite Warehouse & Train the Role Classifier
```bash
python -m data.seed_db
```

### 4. Launch the Streamlit BI Dashboard Locally
```bash
streamlit run app/main.py
```

### 5. Deploy 100% Free on Streamlit Community Cloud
This project runs **completely free** with zero paid API keys required (`local-lsa-tfidf` semantic matching, `scikit-learn` role classifier, `SQLite` analytical warehouse, and deterministic career coaching all work out of the box):
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Select repository **`Sandeep122008/My-Resume-Analyzer`**, branch **`main`**, and main file path **`app/main.py`**.
4. *(Optional)* In **Advanced settings → Secrets**, add `GEMINI_API_KEY = "your_free_ai_studio_key"` if you want Gemini AI Coach enabled in the cloud, or leave Secrets empty for **100% Free Local ML Mode**.
5. Click **Deploy** to get your permanent public `https://*.streamlit.app` portfolio link!

### 6. Optional: Run the FastAPI Microservice & Tests
```bash
uvicorn src.api:app --reload
pytest -v
```
