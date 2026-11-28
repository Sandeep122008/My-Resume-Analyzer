"""Curated skill taxonomy across Python, SQL, AI/ML, Data Science, BI, and Cloud."""

from __future__ import annotations

from dataclasses import dataclass

# Mapping: canonical skill -> (category, [aliases])
SKILL_TAXONOMY: dict[str, tuple[str, list[str]]] = {
    # Programming & Engineering
    "Python": ("Programming", ["python", "python3", "py"]),
    "R": ("Programming", ["r programming", "r language", "rstudio"]),
    "FastAPI": ("Programming", ["fastapi"]),
    "Flask": ("Programming", ["flask"]),
    "Streamlit": ("Programming", ["streamlit"]),
    "Git": ("Programming", ["git", "github", "gitlab"]),
    "Docker": ("Cloud & MLOps", ["docker", "containers"]),
    "REST APIs": ("Programming", ["rest api", "rest apis", "restful api"]),
    "Pytest": ("Programming", ["pytest", "unit testing"]),
    "Object-Oriented Programming": ("Programming", ["oop", "object oriented programming", "object-oriented"]),
    "Pandas": ("Programming", ["pandas"]),
    "NumPy": ("Programming", ["numpy"]),
    "Polars": ("Programming", ["polars"]),

    # SQL & Databases
    "SQL": ("SQL & Databases", ["sql", "t-sql", "pl/sql"]),
    "PostgreSQL": ("SQL & Databases", ["postgresql", "postgres"]),
    "MySQL": ("SQL & Databases", ["mysql"]),
    "SQLite": ("SQL & Databases", ["sqlite"]),
    "BigQuery": ("SQL & Databases", ["bigquery", "google bigquery"]),
    "Snowflake": ("SQL & Databases", ["snowflake"]),
    "Redshift": ("SQL & Databases", ["redshift", "amazon redshift"]),
    "Window Functions": ("SQL & Databases", ["window functions", "window function"]),
    "CTEs": ("SQL & Databases", ["cte", "ctes", "common table expressions"]),
    "Data Modeling": ("SQL & Databases", ["data modeling", "star schema", "dimensional modeling"]),
    "SQLAlchemy": ("SQL & Databases", ["sqlalchemy"]),
    "MongoDB": ("SQL & Databases", ["mongodb", "nosql"]),

    # Machine Learning & AI
    "Machine Learning": ("ML & AI", ["machine learning", "ml"]),
    "Deep Learning": ("ML & AI", ["deep learning", "neural networks"]),
    "Scikit-Learn": ("ML & AI", ["scikit-learn", "sklearn", "scikit learn"]),
    "XGBoost": ("ML & AI", ["xgboost"]),
    "LightGBM": ("ML & AI", ["lightgbm"]),
    "PyTorch": ("ML & AI", ["pytorch"]),
    "TensorFlow": ("ML & AI", ["tensorflow", "keras"]),
    "NLP": ("ML & AI", ["nlp", "natural language processing"]),
    "spaCy": ("ML & AI", ["spacy"]),
    "Transformers": ("ML & AI", ["transformers", "huggingface", "hugging face", "bert"]),
    "Sentence Transformers": ("ML & AI", ["sentence-transformers", "sentence transformers", "embeddings"]),
    "LLMs": ("ML & AI", ["llm", "llms", "large language models", "generative ai", "genai"]),
    "Gemini API": ("ML & AI", ["gemini", "gemini api", "google genai"]),
    "RAG": ("ML & AI", ["rag", "retrieval augmented generation", "retrieval-augmented generation"]),
    "Prompt Engineering": ("ML & AI", ["prompt engineering", "structured output"]),
    "LangChain": ("ML & AI", ["langchain"]),
    "Computer Vision": ("ML & AI", ["computer vision", "opencv"]),
    "Feature Engineering": ("ML & AI", ["feature engineering"]),
    "Hyperparameter Tuning": ("ML & AI", ["hyperparameter tuning", "gridsearchcv", "optuna"]),
    "Model Evaluation": ("ML & AI", ["model evaluation", "roc-auc", "f1 score", "cross-validation", "cross validation"]),

    # Data Science & Statistics
    "Statistics": ("Data Science & Stats", ["statistics", "statistical analysis", "inferential statistics"]),
    "Hypothesis Testing": ("Data Science & Stats", ["hypothesis testing", "p-value", "t-test", "chi-square"]),
    "A/B Testing": ("Data Science & Stats", ["a/b testing", "ab testing", "experimentation"]),
    "Regression Analysis": ("Data Science & Stats", ["regression", "linear regression", "logistic regression"]),
    "Time Series Forecasting": ("Data Science & Stats", ["time series", "forecasting", "arima", "prophet"]),
    "Clustering": ("Data Science & Stats", ["clustering", "k-means", "dbscan", "segmentation"]),
    "Dimensionality Reduction": ("Data Science & Stats", ["pca", "svd", "dimensionality reduction"]),
    "SHAP": ("Data Science & Stats", ["shap", "explainability", "xai"]),
    "SciPy": ("Data Science & Stats", ["scipy", "statsmodels"]),

    # Data Analytics & BI
    "Data Analysis": ("BI & Analytics", ["data analysis", "data analytics", "exploratory data analysis", "eda"]),
    "Data Visualization": ("BI & Analytics", ["data visualization", "storytelling"]),
    "Tableau": ("BI & Analytics", ["tableau"]),
    "Power BI": ("BI & Analytics", ["power bi", "powerbi", "dax"]),
    "Looker": ("BI & Analytics", ["looker", "looker studio"]),
    "Excel": ("BI & Analytics", ["excel", "microsoft excel", "pivot tables", "vlookup", "xlookup"]),
    "Plotly": ("BI & Analytics", ["plotly", "dash"]),
    "Matplotlib": ("BI & Analytics", ["matplotlib", "seaborn"]),
    "KPI Reporting": ("BI & Analytics", ["kpi", "kpis", "dashboarding", "dashboards", "reporting"]),
    "Cohort Analysis": ("BI & Analytics", ["cohort analysis", "funnel analysis", "retention analysis"]),

    # Data Engineering & Cloud
    "ETL / ELT": ("Data Engineering", ["etl", "elt", "data pipeline", "data pipelines"]),
    "Apache Airflow": ("Data Engineering", ["airflow", "apache airflow"]),
    "PySpark": ("Data Engineering", ["pyspark", "apache spark", "spark"]),
    "dbt": ("Data Engineering", ["dbt", "data build tool"]),
    "Kafka": ("Data Engineering", ["kafka", "apache kafka"]),
    "AWS": ("Cloud & MLOps", ["aws", "amazon web services", "s3", "ec2", "sagemaker"]),
    "GCP": ("Cloud & MLOps", ["gcp", "google cloud", "vertex ai"]),
    "Azure": ("Cloud & MLOps", ["azure", "azure ml"]),
    "MLflow": ("Cloud & MLOps", ["mlflow", "model registry"]),
    "CI/CD": ("Cloud & MLOps", ["ci/cd", "github actions"]),
}


@dataclass(frozen=True)
class SkillMatch:
    """Normalized skill extracted from a document."""

    name: str
    category: str
    confidence: float = 1.0
