# InsightAI: AI Business Intelligence Assistant

InsightAI is a portfolio-ready Business Intelligence web application for users who have data but do not have time to clean it, write SQL, and build a dashboard from scratch. Upload a CSV or Excel workbook and the application cleans it, stores a snapshot in SQLite, profiles the fields, generates KPIs and insights, supports interactive exploration, and answers common business questions in natural language.

## Why this project

I chose this project to solve a real decision-making problem rather than create a static dashboard. It demonstrates the full analytics lifecycle: ingestion, cleaning, database storage, SQL analysis, visualization, reporting, and an AI-ready question interface. Those are the same connected skills used by Data Analysts and BI Developers in production teams.

## Architecture

```text
CSV / Excel upload
        |
        v
Streamlit interface --> data_pipeline.py --> cleaned Pandas dataframe
        |                         |                   |
        |                         v                   v
        |                   cleaning audit       analytics.py / insights.py
        |                         |                   |
        v                         v                   v
interactive dashboards <------ SQLite database <--- safe SQL workspace
        |
        v
assistant.py (local analytics answers; optional LLM extension) --> downloadable CSV / Markdown report
```

The frontend is Streamlit, which is well suited to a data product because it turns Python objects into a responsive interface without maintaining a separate JavaScript frontend. The backend services are small Python modules instead of one oversized `app.py`. SQLite is the local persistence layer, so every cleaned upload can be queried with SQL. Plotly provides browser-native interactive charts. The assistant uses deterministic dataframe analysis by default so each answer is explainable and grounded in the uploaded data.

## Technology choices

| Technology | Why it is used |
| --- | --- |
| Python | Readable, mature ecosystem for data processing and rapid product delivery. |
| Pandas | Loads CSV/Excel data, cleans values, infers types, groups data, and exports reports. |
| NumPy | Available for numerical extensions and future scoring or ML work. |
| SQLite | A zero-configuration relational database that makes the portfolio project reproducible. PostgreSQL is the production migration path. |
| Streamlit | Fast path from analysis code to a polished, interactive business application. |
| Plotly | Interactive, presentation-ready charts with hover and zoom behavior. |
| OpenAI API / local assistant | Enables natural-language questions. The local assistant works without an API key and prevents ungrounded answers. |
| Scikit-learn | Recommended next step for reusable preprocessing and predictive models. |
| Git and GitHub | Version history, collaboration, and portfolio visibility. |
| Streamlit Community Cloud / Render | Simple deployment choices for a public demo. |

## Project structure

```text
.
|-- app.py                  # Streamlit UI and orchestration only
|-- src/
|   |-- data_pipeline.py    # File ingestion, type inference, cleaning audit
|   |-- database.py         # SQLite snapshot storage and read-only SQL queries
|   |-- analytics.py        # Profiles, filters, KPIs, and reusable charts
|   |-- insights.py         # Explainable automatic business observations
|   |-- assistant.py        # Grounded natural-language analytics responses
|   `-- reporting.py        # Markdown report generation
|-- database/               # Created at runtime; contains the SQLite file
|-- data/                   # Optional raw and processed local data
|-- outputs/                # Optional exported analysis assets
|-- requirements.txt        # Reproducible Python dependencies
`-- .env.example            # Optional API-key configuration template
```

## Development roadmap

1. **Project setup**: create the virtual environment, repository, dependencies, and modular layout.
2. **Data upload**: accept CSV and Excel files with useful validation errors.
3. **Data cleaning**: standardize column names, infer numeric/date values, fill missing data, and remove duplicate rows.
4. **Database**: persist each cleaned upload in SQLite and expose a constrained read-only SQL workspace.
5. **Dashboard**: deliver a responsive Streamlit shell with an executive overview and clear light/dark appearance control.
6. **EDA**: profile fields, cardinality, data types, and data quality.
7. **Charts**: let the user choose filters, dimensions, measures, aggregations, and visual forms.
8. **Business insights**: generate explainable totals, averages, and leading segments.
9. **AI chat assistant**: map plain-language questions to grounded dataframe calculations; add an LLM response layer after secure key management is available.
10. **Deployment**: push to GitHub and deploy the same dependency set to Streamlit Community Cloud or Render.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Upload a CSV, XLSX, or XLS file. The app accepts general tabular datasets including retail, Superstore, e-commerce, HR, healthcare, finance, and customer data; it does not rely on bank-specific columns.

## Feature workflow and best practices

**Upload and cleaning.** Pandas reads the file, normalizes field names, removes exact duplicate rows, attempts numeric and date conversion only when at least 80% of non-empty values are valid, and fills missing values with a median, mode, or earliest date. Review the audit before interpreting results. A common mistake is treating identifiers or currency-formatted text as ordinary numeric fields without checking the conversion.

**SQL storage.** The cleaned dataframe is written to SQLite with a generated table name. The SQL panel allows only `SELECT`, `WITH`, and `PRAGMA` queries. This makes exploration reproducible while preventing accidental data modification. In a multi-user production deployment, use PostgreSQL plus per-user dataset IDs instead of a shared local SQLite file.

**Dashboards and KPIs.** The overview deliberately chooses the first available measures and dimensions so it works on unknown schemas. The Explore tab is the place to select the business metric and grouping that actually match the uploaded dataset. Avoid calling every number a KPI: a KPI needs a business goal, owner, time window, and target.

**Assistant.** The default assistant calculates its answers from the active dataframe. This prevents an LLM from producing confident but unsupported claims. For richer phrasing, add the OpenAI package and pass a compact, aggregated data context to an API call; never send sensitive row-level data or API keys to the browser.

**Predictive modeling.** The Predict tab automatically identifies classification (for example, churn yes/no) versus regression (for example, sales amount), applies median/mode imputation and one-hot encoding inside a Scikit-learn pipeline, and trains a random forest. It reports a holdout validation score from unseen rows and feature importance. Accuracy is dependent on the dataset, class balance, target quality, and leakage controls; a 99% score should be verified with cross-validation and business review, never guaranteed in advance.

## Deployment

1. Create a GitHub repository and push this project, excluding `.env` and the runtime `database/` directory.
2. In Streamlit Community Cloud, select the repository, branch, and `app.py` entry point.
3. Add `OPENAI_API_KEY` to the platform's secrets manager only if you extend the optional LLM layer.
4. Confirm the deployed app can upload a non-sensitive test file, run a SELECT query, and download an export.
5. For a production system, move to PostgreSQL, add authentication, encrypt uploads at rest, set retention rules, and add monitoring.

## Resume description

Built **InsightAI**, a Streamlit-based Business Intelligence assistant that ingests CSV/Excel datasets, automatically cleans and profiles data, stores analysis-ready snapshots in SQLite, and delivers interactive Plotly dashboards, safe SQL exploration, downloadable reports, and grounded natural-language analytics. Applied Python, Pandas, SQLite, Streamlit, and Plotly to create a reusable SaaS-style analytics workflow for arbitrary tabular datasets.

## 60-second elevator pitch

InsightAI solves the gap between having business data and being able to use it. A user uploads a spreadsheet, and the application cleans it, explains the data quality changes, stores a queryable version in SQLite, and immediately creates KPIs, charts, and business observations. Instead of a dashboard built for one dataset, I designed the pipeline around schema inference so it can adapt to retail, HR, customer, or finance data. The assistant is grounded in dataframe calculations, which makes its answers auditable and is a safer base for adding an LLM later.

## Interview questions

**Why did you use SQLite?** It is lightweight, portable, and ideal for a single-user portfolio deployment. I would use PostgreSQL for concurrent production users, access control, and managed backups.

**How do you prevent AI hallucinations?** The current assistant computes totals, averages, and rankings directly from the dataframe. If adding an LLM, I would provide it aggregated query results, validate generated SQL, and show the calculation behind each answer.

**How is cleaning made generic?** The pipeline standardizes field names, evaluates conversion confidence before changing types, and uses type-specific missing-value strategies. It never depends on a hard-coded business schema.

**What would you improve next?** Authentication, PostgreSQL, per-user data isolation, scheduled refreshes, semantic metric definitions, automated tests, a full PDF export, and a governed LLM-to-SQL layer.

## STAR interview story

**Situation:** Small teams often own spreadsheets but cannot quickly answer performance questions. **Task:** Build a reusable analytics product instead of a dashboard for one file. **Action:** I separated ingestion, cleaning, persistence, profiling, visualization, insight generation, and reporting into testable Python modules, then exposed them through Streamlit. **Result:** The product accepts multiple domain datasets without source-code changes and gives users both executive views and reproducible SQL access.
