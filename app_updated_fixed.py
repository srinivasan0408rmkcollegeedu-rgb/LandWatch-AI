
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sqlite3, hashlib, secrets, json, joblib, os
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

try:
    import folium
    from streamlit_folium import st_folium
    GIS_OK = True
except Exception:
    GIS_OK = False

try:
    import shap
    SHAP_OK = True
except Exception:
    SHAP_OK = False

# ============================================================
# APP CONFIG
# ============================================================
APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "landwatch.db"
HIST_PATH = DATA_DIR / "historical.csv"
MODEL_PATH = DATA_DIR / "model.pkl"
MODEL_META_PATH = DATA_DIR / "model_meta.json"

st.set_page_config(
    page_title="LandWatch AI",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main { background:#0b1120; }
.block-container { padding-top:1.0rem; padding-left:2rem; padding-right:2rem; }
[data-testid="stSidebar"] { background:#111827; }
[data-testid="stMetric"] {
    background:#172033;
    border:1px solid #263247;
    padding:14px;
    border-radius:12px;
}
.section-card {
    padding:18px;
    border:1px solid #263247;
    border-radius:14px;
    background:#101827;
    margin-bottom:16px;
}
.inference {
    padding:16px;
    border:1px solid #2d4260;
    border-radius:12px;
    background:#101c30;
    margin:12px 0 18px 0;
}
.login-box {
    max-width:560px;
    margin:5rem auto 0 auto;
    padding:2rem;
    border:1px solid #263247;
    border-radius:18px;
    background:#111827;
}
.small { color:#9ca3af; font-size:.88rem; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATABASE
# ============================================================
def db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con

def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 210000)
    return salt.hex() + ":" + digest.hex()

def verify_password(password, stored):
    try:
        salt_hex, digest_hex = stored.split(":")
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode(),
            bytes.fromhex(salt_hex),
            210000
        )
        return secrets.compare_digest(digest.hex(), digest_hex)
    except Exception:
        return False

def init_db():
    con = db()
    con.executescript("""
    CREATE TABLE IF NOT EXISTS users(
        username TEXT PRIMARY KEY,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL,
        active INTEGER DEFAULT 1
    );

    CREATE TABLE IF NOT EXISTS active_projects(
        project_id TEXT PRIMARY KEY,
        project_name TEXT,
        project_type TEXT,
        state TEXT,
        district TEXT,
        latitude REAL,
        longitude REAL,
        delay_probability REAL,
        risk TEXT,
        payload TEXT,
        actual_outcome INTEGER,
        feedback_added INTEGER DEFAULT 0,
        created_by TEXT,
        created_at TEXT,
        updated_at TEXT
    );

    CREATE TABLE IF NOT EXISTS audit_log(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        role TEXT,
        action TEXT,
        details TEXT,
        timestamp TEXT
    );
    """)

    defaults = {
        "admin": ("Admin@123", "Admin"),
        "officer": ("Officer@123", "Officer"),
        "analyst": ("Analyst@123", "Analyst"),
        "viewer": ("Viewer@123", "Viewer")
    }

    for username, (password, role) in defaults.items():
        exists = con.execute(
            "SELECT 1 FROM users WHERE username=?",
            (username,)
        ).fetchone()
        if not exists:
            con.execute(
                "INSERT INTO users(username,password_hash,role,active) VALUES(?,?,?,1)",
                (username, hash_password(password), role)
            )

    con.commit()
    con.close()

init_db()

# ============================================================
# AUTH
# ============================================================
ROLE_PERMS = {
    "Admin": {"upload", "train", "predict", "manage", "view", "feedback", "delete"},
    "Officer": {"predict", "view", "feedback"},
    "Analyst": {"upload", "train", "view"},
    "Viewer": {"view"}
}

def audit(action, details=""):
    if not st.session_state.get("user"):
        return
    con = db()
    con.execute(
        """INSERT INTO audit_log(username,role,action,details,timestamp)
           VALUES(?,?,?,?,?)""",
        (
            st.session_state.user["username"],
            st.session_state.user["role"],
            action,
            details,
            datetime.now().isoformat(timespec="seconds")
        )
    )
    con.commit()
    con.close()

def login_screen():
    st.markdown('<div class="login-box">', unsafe_allow_html=True)
    st.title("🗺️ LandWatch AI")
    st.subheader("Secure access")
    st.caption("Land acquisition delay prediction, analytics and GIS monitoring.")

    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", type="password", placeholder="Enter password")
        submit = st.form_submit_button("🔐 Sign in", use_container_width=True)

    if submit:
        con = db()
        row = con.execute(
            "SELECT username,password_hash,role FROM users WHERE username=? AND active=1",
            (username.strip(),)
        ).fetchone()
        con.close()

        if row and verify_password(password, row["password_hash"]):
            st.session_state.user = {
                "username": row["username"],
                "role": row["role"]
            }
            audit("LOGIN_SUCCESS", "Successful login")
            st.rerun()
        else:
            st.error("Invalid username or password.")

    st.info(
        "Prototype accounts: admin / Admin@123, "
        "officer / Officer@123, analyst / Analyst@123, viewer / Viewer@123"
    )
    st.caption("Change default credentials before deployment.")
    st.markdown("</div>", unsafe_allow_html=True)

if "user" not in st.session_state:
    st.session_state.user = None

if not st.session_state.user:
    login_screen()
    st.stop()

def can(action):
    return action in ROLE_PERMS.get(st.session_state.user["role"], set())

# ============================================================
# SESSION STATE
# ============================================================
defaults = {
    "historical_df": None,
    "model": None,
    "features": [],
    "metrics": {},
    "last_prediction": None,
    "model_version": 0,
    "flash": None
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ============================================================
# DATA / MODEL HELPERS
# ============================================================
TARGETS = [
    "delay_status", "delay", "delayed",
    "is_delayed", "delay_flag", "target"
]

DATE_COLUMNS = [
    "date", "project_date", "start_date",
    "approval_date", "notification_date",
    "updated_date", "completion_date"
]

PREFERRED_NUMERIC = [
    "land_area_acres",
    "affected_families",
    "documentation_complete_pct",
    "pending_approvals",
    "approval_delay_days",
    "compensation_paid_pct",
    "compensation_delay_days",
    "legal_cases_count",
    "possession_pct",
    "rehabilitation_completion_pct",
    "coordination_delay_days",
    "stakeholder_responsiveness"
]

def clean_cols(df):
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace("/", "_", regex=False)
    )
    return df

def target_col(df):
    return next((c for c in TARGETS if c in df.columns), None)

def to_binary(series):
    if pd.api.types.is_numeric_dtype(series):
        x = pd.to_numeric(series, errors="coerce")
        vals = sorted(x.dropna().unique())
        if set(vals).issubset({0, 1}):
            return x.astype("Int64")
        if len(vals) == 2:
            return x.map({vals[0]: 0, vals[1]: 1}).astype("Int64")

    x = series.astype(str).str.strip().str.lower()
    positive = {
        "1", "yes", "y", "true",
        "delayed", "delay", "late"
    }
    negative = {
        "0", "no", "n", "false",
        "not delayed", "on time", "ontime"
    }

    out = pd.Series(np.nan, index=series.index, dtype=float)
    out[x.isin(positive)] = 1
    out[x.isin(negative)] = 0

    if out.notna().sum() < series.notna().sum():
        unique = list(x.dropna().unique())
        if len(unique) == 2:
            out = x.map({unique[0]: 0, unique[1]: 1})

    return out.astype("Int64")

def risk(probability):
    if probability >= 70:
        return "CRITICAL"
    if probability >= 45:
        return "HIGH"
    if probability >= 25:
        return "MEDIUM"
    return "LOW"

def risk_color(r):
    return {
        "CRITICAL": "red",
        "HIGH": "orange",
        "MEDIUM": "blue",
        "LOW": "green"
    }.get(str(r).upper(), "gray")

def make_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def build_model():
    return RandomForestClassifier(
        n_estimators=600,
        max_depth=14,
        min_samples_split=6,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

def train_model(df):
    t = target_col(df)
    if not t:
        raise ValueError("No delay target found. Add delay_status with 0/1 or Delayed/Not Delayed.")

    y = to_binary(df[t])
    valid = y.notna()

    d = df.loc[valid].copy()
    y = y.loc[valid].astype(int)

    if y.nunique() != 2:
        raise ValueError("The target must contain both delayed and non-delayed records.")

    drop_cols = {
        t, "project_id", "id",
        "project_name", "latitude", "longitude"
    }

    X = d.drop(
        columns=[c for c in drop_cols if c in d.columns],
        errors="ignore"
    ).copy()

    # Remove empty and constant columns.
    X = X[
        [
            c for c in X.columns
            if X[c].notna().sum() > 0 and X[c].nunique(dropna=True) > 1
        ]
    ]

    if X.empty:
        raise ValueError("No usable predictor columns found.")

    nums = X.select_dtypes(include=np.number).columns.tolist()
    cats = [c for c in X.columns if c not in nums]

    prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median"))
                ]),
                nums
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", make_encoder())
                ]),
                cats
            )
        ],
        remainder="drop"
    )

    model = Pipeline([
        ("prep", prep),
        ("rf", build_model())
    ])

    stratify = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=stratify
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0)
    }

    try:
        metrics["ROC-AUC"] = roc_auc_score(y_test, prob)
    except Exception:
        metrics["ROC-AUC"] = np.nan

    return model, list(X.columns), metrics, y_test, pred, prob

def save_model(model, features, metrics, version):
    joblib.dump(model, MODEL_PATH)

    clean_metrics = {}
    for key, value in metrics.items():
        clean_metrics[key] = None if pd.isna(value) else float(value)

    MODEL_META_PATH.write_text(
        json.dumps(
            {
                "features": features,
                "metrics": clean_metrics,
                "version": int(version)
            },
            indent=2
        )
    )

def load_model():
    if not MODEL_PATH.exists():
        return

    try:
        model = joblib.load(MODEL_PATH)
        meta = json.loads(MODEL_META_PATH.read_text()) if MODEL_META_PATH.exists() else {}

        st.session_state.model = model
        st.session_state.features = meta.get("features", [])
        st.session_state.metrics = meta.get("metrics", {})
        st.session_state.model_version = int(meta.get("version", 1))
    except Exception:
        st.session_state.model = None

def importance_table(model):
    try:
        prep = model.named_steps["prep"]
        rf = model.named_steps["rf"]

        names = prep.get_feature_names_out()
        values = rf.feature_importances_

        return (
            pd.DataFrame({
                "Feature": names,
                "Importance": values
            })
            .sort_values("Importance", ascending=False)
        )
    except Exception:
        return pd.DataFrame(columns=["Feature", "Importance"])

def ensure_model_input(record):
    row = pd.DataFrame([record])

    for feature in st.session_state.features:
        if feature not in row.columns:
            row[feature] = np.nan

    return row[st.session_state.features]

# ============================================================
# ACTIVE PROJECT DATABASE
# ============================================================
def active_df():
    con = db()
    rows = con.execute(
        """SELECT * FROM active_projects
           ORDER BY delay_probability DESC, updated_at DESC"""
    ).fetchall()
    con.close()

    if not rows:
        return pd.DataFrame()

    result = []

    for row in rows:
        item = dict(row)

        try:
            payload = json.loads(item.get("payload") or "{}")
        except Exception:
            payload = {}

        for key, value in payload.items():
            if key not in item or item[key] is None:
                item[key] = value

        result.append(item)

    return pd.DataFrame(result)

def save_active(record):
    now = datetime.now().isoformat(timespec="seconds")

    con = db()

    sql = """
    INSERT INTO active_projects(
        project_id, project_name, project_type,
        state, district, latitude, longitude,
        delay_probability, risk, payload,
        actual_outcome, feedback_added,
        created_by, created_at, updated_at
    )
    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    ON CONFLICT(project_id) DO UPDATE SET
        project_name=excluded.project_name,
        project_type=excluded.project_type,
        state=excluded.state,
        district=excluded.district,
        latitude=excluded.latitude,
        longitude=excluded.longitude,
        delay_probability=excluded.delay_probability,
        risk=excluded.risk,
        payload=excluded.payload,
        updated_at=excluded.updated_at
    """

    con.execute(
        sql,
        (
            str(record["Project ID"]).strip(),
            record["Project Name"],
            record["Project Type"],
            record["State"],
            record["District"],
            float(record["Latitude"]),
            float(record["Longitude"]),
            float(record["Delay Probability (%)"]),
            record["Risk"],
            json.dumps(record),
            None,
            0,
            st.session_state.user["username"],
            now,
            now
        )
    )

    con.commit()
    con.close()

    audit("ACTIVE_PROJECT_SAVED", str(record["Project ID"]))

def delete_active(project_id):
    con = db()
    con.execute(
        "DELETE FROM active_projects WHERE project_id=?",
        (project_id,)
    )
    con.commit()
    con.close()
    audit("ACTIVE_PROJECT_DELETED", project_id)

def update_outcome(project_id, outcome):
    con = db()
    con.execute(
        """UPDATE active_projects
           SET actual_outcome=?, updated_at=?
           WHERE project_id=?""",
        (
            int(outcome),
            datetime.now().isoformat(timespec="seconds"),
            project_id
        )
    )
    con.commit()
    con.close()

def add_feedback_to_history(project_id, outcome):
    con = db()
    row = con.execute(
        "SELECT * FROM active_projects WHERE project_id=?",
        (project_id,)
    ).fetchone()

    if not row:
        con.close()
        return False

    if row["feedback_added"]:
        con.close()
        return False

    payload = json.loads(row["payload"] or "{}")
    payload["delay_status"] = int(outcome)

    useful_cols = [
        "project_type",
        "state",
        "district",
        "land_area_acres",
        "affected_families",
        "documentation_complete_pct",
        "pending_approvals",
        "approval_delay_days",
        "compensation_paid_pct",
        "compensation_delay_days",
        "legal_cases_count",
        "possession_pct",
        "rehabilitation_completion_pct",
        "coordination_delay_days",
        "stakeholder_responsiveness",
        "delay_status"
    ]

    clean = {
        c: payload[c]
        for c in useful_cols
        if c in payload
    }

    hist = st.session_state.historical_df

    if hist is None and HIST_PATH.exists():
        hist = clean_cols(pd.read_csv(HIST_PATH))

    if hist is None:
        hist = pd.DataFrame()

    hist = pd.concat(
        [hist, pd.DataFrame([clean])],
        ignore_index=True
    )

    hist.to_csv(HIST_PATH, index=False)
    st.session_state.historical_df = hist

    con.execute(
        """UPDATE active_projects
           SET actual_outcome=?, feedback_added=1, updated_at=?
           WHERE project_id=?""",
        (
            int(outcome),
            datetime.now().isoformat(timespec="seconds"),
            project_id
        )
    )

    con.commit()
    con.close()

    audit(
        "CONFIRMED_OUTCOME_ADDED",
        f"{project_id}; dataset size={len(hist)}"
    )

    return True

# ============================================================
# ANALYTICS HELPERS
# ============================================================
def recommendations(record):
    checks = [
        (
            float(record.get("approval_delay_days", 0)) >= 90,
            "CRITICAL",
            "Approval delay",
            "Escalate pending approvals and assign a resolution deadline."
        ),
        (
            float(record.get("approval_delay_days", 0)) >= 45,
            "HIGH",
            "Approval delay",
            "Review pending approvals and establish an officer follow-up schedule."
        ),
        (
            float(record.get("compensation_delay_days", 0)) >= 90,
            "CRITICAL",
            "Compensation delay",
            "Prioritize unresolved compensation cases and escalate payment bottlenecks."
        ),
        (
            float(record.get("compensation_delay_days", 0)) >= 45,
            "HIGH",
            "Compensation delay",
            "Review compensation bottlenecks and accelerate payment processing."
        ),
        (
            float(record.get("documentation_complete_pct", 100)) < 60,
            "HIGH",
            "Documentation",
            "Complete missing land, ownership and verification documents."
        ),
        (
            float(record.get("pending_approvals", 0)) >= 3,
            "HIGH",
            "Pending approvals",
            "Create an approval tracker with responsible officers and deadlines."
        ),
        (
            float(record.get("legal_cases_count", 0)) >= 5,
            "CRITICAL",
            "Legal disputes",
            "Assign dedicated legal review and track each dispute to resolution."
        ),
        (
            float(record.get("legal_cases_count", 0)) >= 2,
            "HIGH",
            "Legal disputes",
            "Monitor legal cases and establish resolution timelines."
        ),
        (
            float(record.get("possession_pct", 100)) < 40,
            "HIGH",
            "Possession",
            "Prioritize possession of legally cleared parcels."
        ),
        (
            float(record.get("rehabilitation_completion_pct", 100)) < 50,
            "HIGH",
            "Rehabilitation",
            "Accelerate rehabilitation and resettlement activities."
        ),
        (
            float(record.get("coordination_delay_days", 0)) >= 60,
            "HIGH",
            "Coordination",
            "Conduct an inter-department coordination review."
        ),
        (
            float(record.get("stakeholder_responsiveness", 100)) < 50,
            "MEDIUM",
            "Stakeholder responsiveness",
            "Schedule stakeholder follow-up and grievance resolution."
        ),
        (
            float(record.get("compensation_paid_pct", 100)) < 50,
            "HIGH",
            "Compensation progress",
            "Prioritize pending compensation disbursement."
        )
    ]

    rows = [
        item[1:]
        for item in checks
        if item[0]
    ]

    if not rows:
        rows = [
            (
                "LOW",
                "Overall",
                "Continue normal monitoring; no major intervention is indicated by the entered thresholds."
            )
        ]

    return pd.DataFrame(
        rows,
        columns=["Priority", "Factor", "Recommended Action"]
    )

def prediction_inference(probability):
    p = float(probability)

    if p >= 70:
        return (
            f"The model places this project in the CRITICAL band at {p:.1f}% "
            "predicted delay probability. Immediate administrative review is warranted."
        )

    if p >= 45:
        return (
            f"The project is above the 45% intervention threshold at {p:.1f}%. "
            "Prioritize the strongest risk contributors and monitor the next milestone."
        )

    if p >= 25:
        return (
            f"The project is in the MEDIUM band at {p:.1f}%. "
            "Increase monitoring before the risk escalates."
        )

    return (
        f"The project is currently in the LOW band at {p:.1f}%. "
        "Continue routine monitoring."
    )

def timeline_inference(df):
    values = []

    for col, label in [
        ("approval_delay_days", "Approval"),
        ("compensation_delay_days", "Compensation"),
        ("coordination_delay_days", "Coordination")
    ]:
        if col in df.columns:
            value = pd.to_numeric(
                df[col], errors="coerce"
            ).mean()

            if pd.notna(value):
                values.append((label, value))

    if not values:
        return (
            "No delay-duration fields were detected, so a timeline bottleneck "
            "inference cannot be made."
        )

    worst = max(values, key=lambda x: x[1])

    return (
        f"{worst[0]} has the largest average delay duration "
        f"({worst[1]:.1f} days). This is a prioritization signal, "
        "not proof of causation."
    )

def comparison_inference(table):
    if table.empty:
        return "There are not enough matching indicators for a historical comparison."

    q = table.copy()
    q["absolute_deviation"] = (
        q["Current Project"] - q["Historical Average"]
    ).abs()

    row = q.loc[q["absolute_deviation"].idxmax()]

    direction = (
        "above"
        if row["Current Project"] > row["Historical Average"]
        else "below"
    )

    return (
        f"{row['Indicator']} has the largest absolute deviation from the "
        f"historical average. The current project is {direction} the historical "
        "benchmark. The direction must be interpreted according to whether "
        "higher or lower values are desirable."
    )

def explain_with_shap(model, input_df):
    if not SHAP_OK:
        return None, "SHAP is not installed. Run: pip install shap"

    try:
        prep = model.named_steps["prep"]
        rf = model.named_steps["rf"]

        transformed = prep.transform(input_df)
        names = prep.get_feature_names_out()

        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(transformed)

        # SHAP API differs across versions.
        if isinstance(shap_values, list):
            values = np.asarray(shap_values[1])[0]
        else:
            arr = np.asarray(shap_values)

            if arr.ndim == 3:
                values = arr[0, :, 1]
            elif arr.ndim == 2:
                values = arr[0]
            else:
                values = arr.reshape(-1)

        result = pd.DataFrame({
            "Feature": names,
            "SHAP Impact": values
        })

        result["Absolute Impact"] = result["SHAP Impact"].abs()

        result = (
            result
            .sort_values("Absolute Impact", ascending=False)
            .head(15)
            .drop(columns=["Absolute Impact"])
        )

        result["Direction"] = np.where(
            result["SHAP Impact"] >= 0,
            "Pushes toward DELAY",
            "Pushes toward NOT DELAY"
        )

        return result, None

    except Exception as exc:
        return None, str(exc)

# ============================================================
# LOAD PERSISTED DATA
# ============================================================
if st.session_state.historical_df is None and HIST_PATH.exists():
    try:
        st.session_state.historical_df = clean_cols(
            pd.read_csv(HIST_PATH)
        )
    except Exception:
        pass

if st.session_state.model is None and MODEL_PATH.exists():
    load_model()

# ============================================================
# SIDEBAR / NAVIGATION
# ============================================================
with st.sidebar:
    st.title("🗺️ LandWatch AI")
    st.caption("Predictive Analytics for Land Acquisition")
    st.write(f"👤 **{st.session_state.user['username']}**")
    st.caption(f"Role: {st.session_state.user['role']}")

    if st.button("🚪 Logout", use_container_width=True):
        audit("LOGOUT", "User signed out")
        st.session_state.user = None
        st.rerun()

    st.divider()

    navigation = [
        "🏠 Dashboard",
        "📂 Historical Data",
        "🤖 Model Insights",
        "📝 Officer Prediction",
        "📊 Delay Analytics",
        "⏱ Timeline Analysis",
        "⚖ Comparative Analytics",
        "🗺 GIS Risk Map",
        "🚨 Alerts",
        "🔐 Administration & Audit"
    ]

    page = st.radio("Navigation", navigation)

    st.divider()
    st.caption("AI MODEL")
    st.info(
        "Tuned Random Forest"
        if st.session_state.model is not None
        else "Model not trained"
    )
    st.caption(
        f"Model version: {st.session_state.model_version or '—'}"
    )
    st.caption("Intervention threshold: 45%")

# ============================================================
# DASHBOARD
# ============================================================
if page == "🏠 Dashboard":
    st.title("Land Acquisition Risk Command Center")
    st.caption(
        "Historical intelligence + active project prediction + "
        "GIS monitoring + continuous learning"
    )

    historical = st.session_state.historical_df
    active = active_df()

    # ---------- KPI CALCULATIONS ----------
    if active.empty:
        probabilities = pd.Series(dtype=float)
    else:
        probabilities = pd.to_numeric(
            active["delay_probability"],
            errors="coerce"
        ).dropna()

    hist_rate = None

    if historical is not None and target_col(historical):
        y = to_binary(historical[target_col(historical)])
        if y.notna().any():
            hist_rate = float(y.mean() * 100)

    critical = int((probabilities >= 70).sum())
    high = int(((probabilities >= 45) & (probabilities < 70)).sum())
    medium = int(((probabilities >= 25) & (probabilities < 45)).sum())
    low = int((probabilities < 25).sum())

    k = st.columns(5)
    k[0].metric(
        "Historical Records",
        "0" if historical is None else f"{len(historical):,}"
    )
    k[1].metric("Active Projects", len(active))
    k[2].metric("High / Critical", high + critical)
    k[3].metric("Critical", critical)
    k[4].metric(
        "Average Active Risk",
        "—" if probabilities.empty else f"{probabilities.mean():.1f}%"
    )

    st.divider()

    # ---------- ROW 1 ----------
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("1. Risk Categorization")

        if not active.empty:
            risk_table = pd.DataFrame({
                "Risk": ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                "Projects": [critical, high, medium, low]
            })

            fig = px.pie(
                risk_table,
                names="Risk",
                values="Projects",
                hole=0.58,
                title="Active Portfolio Risk Distribution"
            )
            fig.update_layout(height=380)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(
                "No active projects yet. Go to Officer Prediction, "
                "run a prediction and click Add / Update Active Project."
            )

    with c2:
        st.subheader("2. Historical vs Active Risk")

        rows = []

        if hist_rate is not None:
            rows.append({
                "Source": "Historical delay rate",
                "Risk (%)": hist_rate
            })

        if not probabilities.empty:
            rows.append({
                "Source": "Active predicted risk",
                "Risk (%)": probabilities.mean()
            })

        if rows:
            q = pd.DataFrame(rows)

            fig = px.bar(
                q,
                x="Source",
                y="Risk (%)",
                text="Risk (%)",
                title="Historical Delay Rate vs Current Portfolio Risk"
            )
            fig.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside"
            )
            fig.update_layout(
                height=380,
                yaxis_range=[0, 100]
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Load historical data or add active projects.")

    # ---------- ROW 2 ----------
    c3, c4 = st.columns(2)

    with c3:
        st.subheader("3. State-wise Risk Trend")

        if not active.empty and "state" in active.columns:
            q = active.copy()
            q["delay_probability"] = pd.to_numeric(
                q["delay_probability"],
                errors="coerce"
            )
            q = (
                q.dropna(subset=["delay_probability"])
                .groupby("state")
                .agg(
                    Average_Risk=("delay_probability", "mean"),
                    Projects=("project_id", "count")
                )
                .reset_index()
                .sort_values("Average_Risk", ascending=False)
            )

            if not q.empty:
                fig = px.bar(
                    q,
                    x="state",
                    y="Average_Risk",
                    text="Projects",
                    title="Active Project Risk by State",
                    labels={
                        "state": "State",
                        "Average_Risk": "Average Risk (%)"
                    }
                )
                fig.update_layout(height=380)
                st.plotly_chart(fig, use_container_width=True)

        elif (
            historical is not None
            and "state" in historical.columns
            and target_col(historical)
        ):
            d = historical.copy()
            d["_delay"] = to_binary(
                d[target_col(d)]
            ).astype(float)

            q = (
                d.groupby("state")["_delay"]
                .mean()
                .mul(100)
                .reset_index(name="Delay Rate (%)")
                .sort_values("Delay Rate (%)", ascending=False)
            )

            fig = px.bar(
                q,
                x="state",
                y="Delay Rate (%)",
                title="Historical Delay Rate by State"
            )
            fig.update_layout(height=380)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("State analytics unavailable.")

    with c4:
        st.subheader("4. District-wise Delay Trend")

        if historical is not None and "district" in historical.columns and target_col(historical):
            d = historical.copy()
            d["_delay"] = to_binary(
                d[target_col(d)]
            ).astype(float)

            q = (
                d.groupby("district")["_delay"]
                .agg(["mean", "count"])
                .reset_index()
            )
            q["Delay Rate (%)"] = q["mean"] * 100
            q = (
                q.sort_values("Delay Rate (%)", ascending=False)
                .head(15)
            )

            fig = px.bar(
                q.sort_values("Delay Rate (%)"),
                x="Delay Rate (%)",
                y="district",
                orientation="h",
                text="count",
                title="Top Districts by Historical Delay Rate"
            )
            fig.update_layout(height=450)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("District analytics unavailable.")

    # ---------- ROW 3 ----------
    c5, c6 = st.columns(2)

    with c5:
        st.subheader("5. Timeline Analysis")

        if historical is not None:
            stages = [
                ("Documentation", "documentation_complete_pct"),
                ("Compensation", "compensation_paid_pct"),
                ("Possession", "possession_pct"),
                ("Rehabilitation", "rehabilitation_completion_pct")
            ]

            rows = []

            for label, col in stages:
                if col in historical.columns:
                    value = pd.to_numeric(
                        historical[col],
                        errors="coerce"
                    ).mean()

                    if pd.notna(value):
                        rows.append({
                            "Stage": label,
                            "Average Progress (%)": value
                        })

            if rows:
                q = pd.DataFrame(rows)

                fig = px.bar(
                    q.sort_values("Average Progress (%)"),
                    x="Average Progress (%)",
                    y="Stage",
                    orientation="h",
                    title="Historical Acquisition Lifecycle Progress"
                )
                fig.update_layout(height=380)
                st.plotly_chart(fig, use_container_width=True)

                bottleneck = q.loc[
                    q["Average Progress (%)"].idxmin()
                ]

                st.caption(
                    f"Potential bottleneck: {bottleneck['Stage']} "
                    f"({bottleneck['Average Progress (%)']:.1f}% average progress)."
                )
            else:
                st.info("No lifecycle progress fields detected.")
        else:
            st.info("Upload historical data first.")

    with c6:
        st.subheader("6. Performance Indicators")

        source = active if not active.empty else historical

        if source is not None and not source.empty:
            indicator_map = [
                ("approval_delay_days", "Approval Delay (days)"),
                ("compensation_delay_days", "Compensation Delay (days)"),
                ("documentation_complete_pct", "Documentation (%)"),
                ("compensation_paid_pct", "Compensation Paid (%)"),
                ("possession_pct", "Possession (%)"),
                ("rehabilitation_completion_pct", "Rehabilitation (%)"),
                ("coordination_delay_days", "Coordination Delay (days)")
            ]

            rows = []

            for col, label in indicator_map:
                if col in source.columns:
                    value = pd.to_numeric(
                        source[col],
                        errors="coerce"
                    ).mean()

                    if pd.notna(value):
                        rows.append({
                            "Indicator": label,
                            "Average": value
                        })

            if rows:
                q = pd.DataFrame(rows)

                fig = px.bar(
                    q,
                    x="Indicator",
                    y="Average",
                    title="Portfolio Performance Indicators"
                )
                fig.update_layout(
                    height=420,
                    xaxis_tickangle=-35
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Performance fields not detected.")
        else:
            st.info("No data available.")

    # ---------- ROW 4 ----------
    st.subheader("7. High-Priority Project Queue")

    if not active.empty:
        q = active.copy()
        q["delay_probability"] = pd.to_numeric(
            q["delay_probability"],
            errors="coerce"
        )

        q = q[q["delay_probability"] >= 45].sort_values(
            "delay_probability",
            ascending=False
        )

        if not q.empty:
            cols = [
                "project_id",
                "project_name",
                "project_type",
                "state",
                "district",
                "delay_probability",
                "risk",
                "created_by",
                "updated_at"
            ]

            st.dataframe(
                q[[c for c in cols if c in q.columns]].rename(
                    columns={
                        "project_id": "Project ID",
                        "project_name": "Project",
                        "project_type": "Type",
                        "state": "State",
                        "district": "District",
                        "delay_probability": "Delay Probability (%)",
                        "risk": "Risk",
                        "created_by": "Added By",
                        "updated_at": "Last Updated"
                    }
                ),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("No active project currently exceeds the 45% intervention threshold.")
    else:
        st.info("Active projects will appear here immediately after they are saved.")

    # ---------- ROW 5 ----------
    st.subheader("8. Dashboard Inference")

    inference_parts = []

    if hist_rate is not None:
        inference_parts.append(
            f"Historical delay rate is {hist_rate:.1f}%."
        )

    if not probabilities.empty:
        inference_parts.append(
            f"The active portfolio has {len(active)} projects with "
            f"average predicted risk of {probabilities.mean():.1f}%."
        )

        highest = active.loc[
            pd.to_numeric(
                active["delay_probability"],
                errors="coerce"
            ).idxmax()
        ]

        inference_parts.append(
            f"The highest-risk active project is "
            f"{highest.get('project_name', 'Unknown')} "
            f"at {float(highest['delay_probability']):.1f}%."
        )

    if not inference_parts:
        inference_parts.append(
            "Upload historical data and add active projects to generate portfolio-level inference."
        )

    st.markdown(
        '<div class="inference"><b>AI Inference</b><br>'
        + " ".join(inference_parts)
        + '<br><br><span class="small">'
          'These are analytical signals from the available data and model; '
          'they should not be interpreted as proof of causation.</span></div>',
        unsafe_allow_html=True
    )

# ============================================================
# HISTORICAL DATA
# ============================================================
elif page == "📂 Historical Data":
    st.title("Historical Dataset")
    st.caption(
        "Upload the historical dataset used to understand past delay patterns "
        "and train the prediction model."
    )

    if not can("upload"):
        st.warning("Your role cannot upload or modify historical training data.")
    else:
        uploaded = st.file_uploader(
            "Upload historical CSV",
            type=["csv"]
        )

        if uploaded:
            df = clean_cols(pd.read_csv(uploaded))
            st.session_state.historical_df = df
            df.to_csv(HIST_PATH, index=False)

            audit(
                "HISTORICAL_DATA_UPLOADED",
                f"{len(df)} rows, {len(df.columns)} columns"
            )

            st.success(
                f"Loaded {len(df):,} historical records."
            )

    df = st.session_state.historical_df

    if df is not None:
        target = target_col(df)
        y = to_binary(df[target]) if target else None

        k = st.columns(5)
        k[0].metric("Records", f"{len(df):,}")
        k[1].metric("Columns", len(df.columns))
        k[2].metric(
            "Delayed",
            "—" if y is None else int((y == 1).sum())
        )
        k[3].metric(
            "Delay Rate",
            "—" if y is None else f"{y.mean()*100:.1f}%"
        )
        k[4].metric(
            "States",
            df["state"].nunique() if "state" in df.columns else "—"
        )

        st.subheader("Dataset Preview")
        st.dataframe(
            df.head(30),
            use_container_width=True
        )

        st.subheader("Data Quality")
        quality = pd.DataFrame({
            "Column": df.columns,
            "Type": [str(df[c].dtype) for c in df.columns],
            "Missing": [int(df[c].isna().sum()) for c in df.columns],
            "Missing %": [
                round(df[c].isna().mean()*100, 2)
                for c in df.columns
            ],
            "Unique": [
                int(df[c].nunique(dropna=True))
                for c in df.columns
            ]
        })

        st.dataframe(
            quality,
            use_container_width=True,
            hide_index=True
        )

        if target:
            counts = pd.DataFrame({
                "Status": ["Not Delayed", "Delayed"],
                "Projects": [
                    int((y == 0).sum()),
                    int((y == 1).sum())
                ]
            })

            fig = px.pie(
                counts,
                names="Status",
                values="Projects",
                hole=.58,
                title="Historical Delay Distribution"
            )
            fig.update_layout(height=420)
            st.plotly_chart(fig, use_container_width=True)

            if can("train"):
                if st.button(
                    "🤖 Train / Retrain Tuned Random Forest",
                    use_container_width=True
                ):
                    with st.spinner("Training tuned Random Forest..."):
                        try:
                            model, features, metrics, _, _, _ = train_model(df)

                            st.session_state.model = model
                            st.session_state.features = features
                            st.session_state.metrics = metrics
                            st.session_state.model_version += 1

                            save_model(
                                model,
                                features,
                                metrics,
                                st.session_state.model_version
                            )

                            audit(
                                "MODEL_TRAINED",
                                f"Version {st.session_state.model_version}"
                            )

                            st.success(
                                f"Model version {st.session_state.model_version} trained and saved."
                            )

                        except Exception as exc:
                            st.error(str(exc))
        else:
            st.warning(
                "Add delay_status (0/1 or Delayed/Not Delayed) "
                "for supervised machine learning."
            )

# ============================================================
# MODEL INSIGHTS
# ============================================================
elif page == "🤖 Model Insights":
    st.title("Model Insights & Explainable AI")

    if st.session_state.model is None:
        st.warning("Train the model from Historical Data first.")
    else:
        metrics = st.session_state.metrics

        k = st.columns(5)

        for col, metric_name in zip(
            k,
            ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
        ):
            value = metrics.get(metric_name)

            col.metric(
                metric_name,
                "—" if value is None or pd.isna(value)
                else f"{float(value):.3f}"
            )

        st.subheader("Feature Importance")

        importance = importance_table(
            st.session_state.model
        )

        if not importance.empty:
            fig = px.bar(
                importance.head(15).sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top Predictive Factors"
            )
            fig.update_layout(height=550)
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                importance.head(30).round(5),
                use_container_width=True,
                hide_index=True
            )

        st.subheader("Model Inference")

        st.markdown(
            '<div class="inference">'
            "The Random Forest identifies patterns associated with delayed "
            "projects in the historical training data. Feature importance "
            "shows how much each fitted feature contributes to the model's "
            "prediction process. It does not prove that a feature causes delay."
            "</div>",
            unsafe_allow_html=True
        )

# ============================================================
# OFFICER PREDICTION
# ============================================================
elif page == "📝 Officer Prediction":
    st.title("Officer Project Prediction")
    st.caption(
        "Enter the latest project information. The model predicts delay risk, "
        "explains the prediction and can add the project to the live portfolio."
    )

    if not can("predict"):
        st.error("Your role does not have prediction access.")
        st.stop()

    if st.session_state.model is None:
        st.warning(
            "No trained model is available. Upload historical data and train "
            "the Tuned Random Forest first."
        )

    with st.form("officer_prediction_form"):
        st.subheader("Project Identity")

        a, b, c = st.columns(3)

        with a:
            project_id = st.text_input(
                "Project ID",
                "LA-00001"
            )
            project_name = st.text_input(
                "Project Name",
                "New Infrastructure Project"
            )
            project_type = st.selectbox(
                "Project Type",
                [
                    "Highway",
                    "Railway",
                    "Industrial",
                    "Irrigation",
                    "Airport",
                    "Metro",
                    "Other"
                ]
            )

        with b:
            state = st.text_input(
                "State",
                "Tamil Nadu"
            )
            district = st.text_input(
                "District",
                "Chennai"
            )
            land_area = st.number_input(
                "Land Area (acres)",
                min_value=0.0,
                max_value=1000000.0,
                value=100.0
            )

        with c:
            affected_families = st.number_input(
                "Affected Families",
                min_value=0,
                max_value=1000000,
                value=100
            )
            latitude = st.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=13.082700,
                format="%.6f"
            )
            longitude = st.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=80.270700,
                format="%.6f"
            )

        st.subheader("Current Acquisition Status")

        a, b, c = st.columns(3)

        with a:
            approval_delay = st.number_input(
                "Approval Delay (days)",
                0,
                10000,
                60
            )
            compensation_delay = st.number_input(
                "Compensation Delay (days)",
                0,
                10000,
                45
            )
            pending_approvals = st.number_input(
                "Pending Approvals",
                0,
                1000,
                1
            )
            legal_cases = st.number_input(
                "Legal Disputes / Cases",
                0,
                1000,
                0
            )

        with b:
            compensation_paid = st.slider(
                "Compensation Paid (%)",
                0,
                100,
                70
            )
            documentation = st.slider(
                "Documentation Complete (%)",
                0,
                100,
                75
            )
            possession = st.slider(
                "Possession (%)",
                0,
                100,
                60
            )

        with c:
            rehabilitation = st.slider(
                "Rehabilitation Completion (%)",
                0,
                100,
                55
            )
            coordination_delay = st.number_input(
                "Coordination Delay (days)",
                0,
                10000,
                30
            )
            stakeholder = st.slider(
                "Stakeholder Responsiveness (%)",
                0,
                100,
                70
            )

        submitted = st.form_submit_button(
            "🔍 Predict Delay Risk",
            use_container_width=True
        )

    if submitted:
        if st.session_state.model is None:
            st.error("Train the model first.")
        else:
            record_features = {
                "project_type": project_type,
                "state": state.strip(),
                "district": district.strip(),
                "land_area_acres": land_area,
                "affected_families": affected_families,
                "documentation_complete_pct": documentation,
                "pending_approvals": pending_approvals,
                "approval_delay_days": approval_delay,
                "compensation_paid_pct": compensation_paid,
                "compensation_delay_days": compensation_delay,
                "legal_cases_count": legal_cases,
                "possession_pct": possession,
                "rehabilitation_completion_pct": rehabilitation,
                "coordination_delay_days": coordination_delay,
                "stakeholder_responsiveness": stakeholder
            }

            try:
                x = ensure_model_input(record_features)

                probability = (
                    float(
                        st.session_state.model.predict_proba(x)[0, 1]
                    ) * 100
                )

                risk_level = risk(probability)

                record = {
                    "Project ID": project_id.strip(),
                    "Project Name": project_name.strip(),
                    "Project Type": project_type,
                    "State": state.strip(),
                    "District": district.strip(),
                    "Latitude": latitude,
                    "Longitude": longitude,
                    "Delay Probability (%)": round(probability, 2),
                    "Risk": risk_level,
                    **record_features
                }

                st.session_state.last_prediction = record
                audit(
                    "PREDICTION",
                    f"{project_id}; {probability:.2f}%; {risk_level}"
                )

            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    record = st.session_state.last_prediction

    if record:
        st.divider()

        k = st.columns(3)

        k[0].metric(
            "Delay Probability",
            f"{record['Delay Probability (%)']:.2f}%"
        )
        k[1].metric(
            "Risk Level",
            record["Risk"]
        )
        k[2].metric(
            "Intervention Threshold",
            "45%"
        )

        st.markdown(
            '<div class="inference"><b>AI Inference</b><br>'
            + prediction_inference(record["Delay Probability (%)"])
            + "</div>",
            unsafe_allow_html=True
        )

        # -------- Performance chart --------
        st.subheader("Performance Indicators")

        indicator_rows = [
            ("Approval Delay", record["approval_delay_days"]),
            ("Compensation Delay", record["compensation_delay_days"]),
            ("Documentation", record["documentation_complete_pct"]),
            ("Compensation Paid", record["compensation_paid_pct"]),
            ("Possession", record["possession_pct"]),
            ("Rehabilitation", record["rehabilitation_completion_pct"]),
            ("Coordination Delay", record["coordination_delay_days"]),
            ("Stakeholder Responsiveness", record["stakeholder_responsiveness"])
        ]

        indicator_df = pd.DataFrame(
            indicator_rows,
            columns=["Indicator", "Value"]
        )

        fig = px.bar(
            indicator_df,
            x="Indicator",
            y="Value",
            text="Value",
            title="Current Project Indicators"
        )
        fig.update_layout(
            height=430,
            xaxis_tickangle=-35
        )
        st.plotly_chart(fig, use_container_width=True)

        # -------- SHAP --------
        st.subheader("Explainable AI — SHAP")

        # Rebuild the model input from the persisted prediction record.
        # record_features only exists during form submission; after Streamlit
        # reruns, last_prediction is restored from session state instead.
        shap_input = ensure_model_input(record)

        shap_df, shap_error = explain_with_shap(
            st.session_state.model,
            shap_input
        )

        if shap_df is not None and not shap_df.empty:
            fig = px.bar(
                shap_df.sort_values("SHAP Impact"),
                x="SHAP Impact",
                y="Feature",
                orientation="h",
                color="Direction",
                title="Why This Project Received This Risk Prediction"
            )
            fig.update_layout(height=550)
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                shap_df.round(5),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Positive SHAP impact pushes the prediction toward DELAY; "
                "negative impact pushes it toward NOT DELAY. SHAP explains "
                "the fitted model and is not proof of causation."
            )
        else:
            st.info(shap_error)

        # -------- Recommendations --------
        st.subheader("Recommended Actions")
        st.dataframe(
            recommendations(record),
            use_container_width=True,
            hide_index=True
        )

        # -------- Save to portfolio --------
        st.subheader("Live Portfolio")

        st.info(
            "Clicking the button below permanently stores this project in "
            "the SQLite portfolio. Dashboard, GIS and Alerts immediately "
            "read the same record."
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            if st.button(
                "➕ Add / Update Active Project",
                use_container_width=True
            ):
                if not record["Project ID"]:
                    st.error("Project ID is required.")
                else:
                    save_active(record)
                    st.session_state.flash = (
                        f"{record['Project Name']} was saved to the active portfolio."
                    )
                    st.rerun()

        with c2:
            if can("feedback"):
                if st.button(
                    "✅ Actual Outcome: Delayed",
                    use_container_width=True
                ):
                    save_active(record)
                    added = add_feedback_to_history(
                        record["Project ID"],
                        1
                    )

                    if added:
                        st.session_state.flash = (
                            "Confirmed delayed outcome added to historical data. "
                            "Retrain the model to learn from it."
                        )
                    else:
                        st.session_state.flash = (
                            "This project outcome was already added."
                        )

                    st.rerun()

        with c3:
            if can("feedback"):
                if st.button(
                    "🟢 Actual Outcome: Not Delayed",
                    use_container_width=True
                ):
                    save_active(record)
                    added = add_feedback_to_history(
                        record["Project ID"],
                        0
                    )

                    if added:
                        st.session_state.flash = (
                            "Confirmed non-delayed outcome added to historical data. "
                            "Retrain the model to learn from it."
                        )
                    else:
                        st.session_state.flash = (
                            "This project outcome was already added."
                        )

                    st.rerun()

        # -------- Existing active projects --------
        active = active_df()

        if not active.empty:
            st.subheader("Saved Active Projects")

            show_cols = [
                "project_id",
                "project_name",
                "state",
                "district",
                "delay_probability",
                "risk",
                "latitude",
                "longitude",
                "updated_at"
            ]

            st.dataframe(
                active[
                    [c for c in show_cols if c in active.columns]
                ],
                use_container_width=True,
                hide_index=True
            )

# ============================================================
# DELAY ANALYTICS
# ============================================================
elif page == "📊 Delay Analytics":
    st.title("Delay Analytics")

    df = st.session_state.historical_df

    if df is None:
        st.info("Upload historical data first.")
    elif not target_col(df):
        st.warning("The dataset needs a delay_status target.")
    else:
        d = df.copy()
        d["_delay"] = to_binary(
            d[target_col(d)]
        ).astype(float)

        c1, c2 = st.columns(2)

        with c1:
            counts = pd.DataFrame({
                "Status": ["Not Delayed", "Delayed"],
                "Projects": [
                    int((d["_delay"] == 0).sum()),
                    int((d["_delay"] == 1).sum())
                ]
            })

            fig = px.pie(
                counts,
                names="Status",
                values="Projects",
                hole=.58,
                title="Delay Distribution"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            if "project_type" in d.columns:
                q = (
                    d.groupby("project_type")["_delay"]
                    .mean()
                    .mul(100)
                    .reset_index(name="Delay Rate (%)")
                    .sort_values("Delay Rate (%)", ascending=False)
                )

                fig = px.bar(
                    q,
                    x="project_type",
                    y="Delay Rate (%)",
                    title="Delay Rate by Project Type"
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

        if "state" in d.columns:
            q = (
                d.groupby("state")["_delay"]
                .agg(["mean", "count"])
                .reset_index()
            )
            q["Delay Rate (%)"] = q["mean"] * 100
            q = q.sort_values(
                "Delay Rate (%)",
                ascending=False
            )

            fig = px.bar(
                q,
                x="state",
                y="Delay Rate (%)",
                text="count",
                title="State-wise Historical Delay Trend"
            )
            fig.update_layout(height=450)
            st.plotly_chart(fig, use_container_width=True)

        if "district" in d.columns:
            q = (
                d.groupby("district")["_delay"]
                .agg(["mean", "count"])
                .reset_index()
            )
            q["Delay Rate (%)"] = q["mean"] * 100
            q = q.sort_values(
                "Delay Rate (%)",
                ascending=False
            ).head(20)

            fig = px.bar(
                q.sort_values("Delay Rate (%)"),
                x="Delay Rate (%)",
                y="district",
                orientation="h",
                text="count",
                title="Top District-wise Historical Delay Trend"
            )
            fig.update_layout(height=550)
            st.plotly_chart(fig, use_container_width=True)

        # Delay-duration analysis
        duration_cols = [
            c for c in [
                "approval_delay_days",
                "compensation_delay_days",
                "coordination_delay_days"
            ]
            if c in d.columns
        ]

        if duration_cols:
            rows = []

            for col in duration_cols:
                rows.append({
                    "Process": col.replace("_", " ").title(),
                    "Average Days": pd.to_numeric(
                        d[col],
                        errors="coerce"
                    ).mean()
                })

            fig = px.bar(
                pd.DataFrame(rows),
                x="Process",
                y="Average Days",
                title="Average Delay Duration by Process"
            )
            fig.update_layout(height=420)
            st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TIMELINE
# ============================================================
elif page == "⏱ Timeline Analysis":
    st.title("Timeline Analysis")
    st.caption(
        f"Authenticated as {st.session_state.user['username']} "
        f"({st.session_state.user['role']})"
    )

    df = st.session_state.historical_df

    if df is None:
        st.info("Upload historical data first.")
    else:
        stages = [
            ("Documentation", "documentation_complete_pct"),
            ("Compensation", "compensation_paid_pct"),
            ("Possession", "possession_pct"),
            ("Rehabilitation", "rehabilitation_completion_pct")
        ]

        rows = []

        for label, col in stages:
            if col in df.columns:
                value = pd.to_numeric(
                    df[col],
                    errors="coerce"
                ).mean()

                if pd.notna(value):
                    rows.append({
                        "Stage": label,
                        "Average Progress (%)": value
                    })

        if rows:
            q = pd.DataFrame(rows)

            fig = px.bar(
                q.sort_values("Average Progress (%)"),
                x="Average Progress (%)",
                y="Stage",
                orientation="h",
                title="Acquisition Lifecycle Progress"
            )
            fig.update_layout(height=430)
            st.plotly_chart(fig, use_container_width=True)

            bottleneck = q.loc[
                q["Average Progress (%)"].idxmin()
            ]

            st.info(
                f"Potential bottleneck: {bottleneck['Stage']} "
                f"with {bottleneck['Average Progress (%)']:.1f}% "
                "average progress."
            )

        delay_cols = [
            c for c in [
                "approval_delay_days",
                "compensation_delay_days",
                "coordination_delay_days"
            ]
            if c in df.columns
        ]

        if delay_cols:
            rows = []

            for col in delay_cols:
                rows.append({
                    "Process": col.replace("_", " ").title(),
                    "Average Days": pd.to_numeric(
                        df[col],
                        errors="coerce"
                    ).mean()
                })

            q = pd.DataFrame(rows)

            fig = px.bar(
                q.sort_values("Average Days"),
                x="Average Days",
                y="Process",
                orientation="h",
                title="Average Timeline Delay Duration"
            )
            fig.update_layout(height=430)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(
                '<div class="inference"><b>Timeline Inference</b><br>'
                + timeline_inference(df)
                + "</div>",
                unsafe_allow_html=True
            )

        date_col = next(
            (c for c in DATE_COLUMNS if c in df.columns),
            None
        )

        if date_col and target_col(df):
            q = df.copy()

            q[date_col] = pd.to_datetime(
                q[date_col],
                errors="coerce"
            )

            q["_delay"] = to_binary(
                q[target_col(q)]
            ).astype(float)

            q = q.dropna(subset=[date_col])

            if len(q) > 2:
                monthly = (
                    q.set_index(date_col)["_delay"]
                    .resample("ME")
                    .mean()
                    .reset_index()
                )

                monthly["Delay Rate (%)"] = (
                    monthly["_delay"] * 100
                )

                fig = px.line(
                    monthly,
                    x=date_col,
                    y="Delay Rate (%)",
                    markers=True,
                    title="Historical Delay Rate Over Time"
                )
                fig.update_layout(height=430)
                st.plotly_chart(fig, use_container_width=True)

        active = active_df()

        if not active.empty:
            st.subheader("Active Project Timeline Signals")

            cols = [
                "project_id",
                "project_name",
                "state",
                "district",
                "approval_delay_days",
                "compensation_delay_days",
                "possession_pct",
                "rehabilitation_completion_pct",
                "delay_probability",
                "risk"
            ]

            st.dataframe(
                active[
                    [c for c in cols if c in active.columns]
                ],
                use_container_width=True,
                hide_index=True
            )

# ============================================================
# COMPARATIVE ANALYTICS
# ============================================================
elif page == "⚖ Comparative Analytics":
    st.title("Comparative Analytics")
    st.caption(
        "Compare the current officer-entered project with historical averages."
    )

    historical = st.session_state.historical_df
    record = st.session_state.last_prediction

    if historical is None:
        st.info("Upload historical data first.")
    elif record is None:
        st.info(
            "Run an Officer Prediction first. The prediction becomes the "
            "current project for comparison."
        )
    else:
        pairs = [
            ("approval_delay_days", "Approval Delay"),
            ("compensation_delay_days", "Compensation Delay"),
            ("compensation_paid_pct", "Compensation Paid"),
            ("documentation_complete_pct", "Documentation"),
            ("possession_pct", "Possession"),
            ("rehabilitation_completion_pct", "Rehabilitation"),
            ("coordination_delay_days", "Coordination Delay")
        ]

        rows = []

        for col, label in pairs:
            if col in historical.columns and col in record:
                historical_avg = pd.to_numeric(
                    historical[col],
                    errors="coerce"
                ).mean()

                if pd.notna(historical_avg):
                    rows.append({
                        "Indicator": label,
                        "Historical Average": historical_avg,
                        "Current Project": float(record[col])
                    })

        comparison = pd.DataFrame(rows)

        if not comparison.empty:
            st.dataframe(
                comparison.round(2),
                use_container_width=True,
                hide_index=True
            )

            melted = comparison.melt(
                id_vars="Indicator",
                var_name="Source",
                value_name="Value"
            )

            fig = px.bar(
                melted,
                x="Indicator",
                y="Value",
                color="Source",
                barmode="group",
                title="Historical Average vs Current Project"
            )
            fig.update_layout(
                height=480,
                xaxis_tickangle=-35
            )
            st.plotly_chart(fig, use_container_width=True)

            comparison["Deviation"] = (
                comparison["Current Project"]
                - comparison["Historical Average"]
            )

            fig = px.bar(
                comparison.sort_values("Deviation"),
                x="Deviation",
                y="Indicator",
                orientation="h",
                title="Current Project Deviation from Historical Average"
            )
            fig.update_layout(height=480)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(
                '<div class="inference"><b>Comparative Inference</b><br>'
                + comparison_inference(comparison)
                + "</div>",
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="inference"><b>Prediction Inference</b><br>'
                + prediction_inference(
                    record["Delay Probability (%)"]
                )
                + "</div>",
                unsafe_allow_html=True
            )
        else:
            st.warning(
                "No matching historical/current indicators were found."
            )

# ============================================================
# GIS
# ============================================================
elif page == "🗺 GIS Risk Map":
    st.title("GIS Risk Map — India")
    st.caption(
        "One India map showing active officer projects and important "
        "historical projects with valid latitude/longitude."
    )

    if not GIS_OK:
        st.error(
            "GIS packages are missing. Run: "
            "pip install folium streamlit-folium"
        )
    else:
        active = active_df()
        historical = st.session_state.historical_df

        # ---------- ACTIVE DATA ----------
        active_map = pd.DataFrame()

        if not active.empty:
            active_map = active.copy()

            active_map["latitude"] = pd.to_numeric(
                active_map["latitude"],
                errors="coerce"
            )
            active_map["longitude"] = pd.to_numeric(
                active_map["longitude"],
                errors="coerce"
            )
            active_map["delay_probability"] = pd.to_numeric(
                active_map["delay_probability"],
                errors="coerce"
            )

            active_map = active_map.dropna(
                subset=[
                    "latitude",
                    "longitude",
                    "delay_probability"
                ]
            )

        # ---------- HISTORICAL DATA ----------
        historical_map = pd.DataFrame()

        if historical is not None:
            lat_col = next(
                (
                    c for c in [
                        "latitude",
                        "lat",
                        "project_latitude"
                    ]
                    if c in historical.columns
                ),
                None
            )

            lon_col = next(
                (
                    c for c in [
                        "longitude",
                        "lon",
                        "lng",
                        "project_longitude"
                    ]
                    if c in historical.columns
                ),
                None
            )

            if lat_col and lon_col:
                h = historical.copy()

                h["latitude"] = pd.to_numeric(
                    h[lat_col],
                    errors="coerce"
                )
                h["longitude"] = pd.to_numeric(
                    h[lon_col],
                    errors="coerce"
                )

                h = h.dropna(
                    subset=["latitude", "longitude"]
                )

                # If a trained model exists, calculate historical model risk.
                if st.session_state.model is not None:
                    try:
                        target = target_col(h)

                        if target:
                            model_input = h.drop(
                                columns=[target],
                                errors="ignore"
                            )

                        else:
                            model_input = h.copy()

                        model_input = model_input.drop(
                            columns=[
                                "project_id",
                                "id",
                                "project_name",
                                "latitude",
                                "longitude"
                            ],
                            errors="ignore"
                        )

                        for feature in st.session_state.features:
                            if feature not in model_input.columns:
                                model_input[feature] = np.nan

                        model_input = model_input[
                            st.session_state.features
                        ]

                        h["delay_probability"] = (
                            st.session_state.model
                            .predict_proba(model_input)[:, 1]
                            * 100
                        )

                        h["risk"] = h[
                            "delay_probability"
                        ].apply(risk)

                    except Exception:
                        h["delay_probability"] = np.nan
                        h["risk"] = "HISTORICAL"
                else:
                    # Without a model, use actual delayed status as the
                    # importance signal rather than inventing probabilities.
                    if target_col(h):
                        y = to_binary(
                            h[target_col(h)]
                        )

                        h["delay_probability"] = np.where(
                            y == 1,
                            100.0,
                            0.0
                        )
                        h["risk"] = np.where(
                            y == 1,
                            "DELAYED",
                            "NOT DELAYED"
                        )
                    else:
                        h["delay_probability"] = np.nan
                        h["risk"] = "HISTORICAL"

                # Important historical projects:
                # prefer model-predicted high-risk projects; otherwise
                # actual delayed records. Limit map density.
                if "delay_probability" in h.columns:
                    h = h.sort_values(
                        "delay_probability",
                        ascending=False
                    ).head(100)

                historical_map = h.copy()

        # ---------- FILTERS ----------
        f1, f2, f3 = st.columns(3)

        with f1:
            layer = st.multiselect(
                "Map layers",
                [
                    "Active Projects",
                    "Important Historical Projects"
                ],
                default=[
                    "Active Projects",
                    "Important Historical Projects"
                ]
            )

        with f2:
            risk_filter = st.selectbox(
                "Active risk filter",
                ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"]
            )

        with f3:
            historical_only_high = st.checkbox(
                "Historical: show only risk ≥45%",
                value=False
            )

        map_df_active = active_map.copy()

        if (
            not map_df_active.empty
            and risk_filter != "ALL"
            and "risk" in map_df_active.columns
        ):
            map_df_active = map_df_active[
                map_df_active["risk"].astype(str).str.upper()
                == risk_filter
            ]

        map_df_hist = historical_map.copy()

        if (
            historical_only_high
            and not map_df_hist.empty
            and "delay_probability" in map_df_hist.columns
        ):
            map_df_hist = map_df_hist[
                pd.to_numeric(
                    map_df_hist["delay_probability"],
                    errors="coerce"
                ) >= 45
            ]

        # ---------- MAP ----------
        india_map = folium.Map(
            location=[22.5, 79.0],
            zoom_start=5,
            tiles="OpenStreetMap",
            control_scale=True
        )

        active_layer = folium.FeatureGroup(
            name="Active Officer Projects",
            show="Active Projects" in layer
        )

        historical_layer = folium.FeatureGroup(
            name="Important Historical Projects",
            show="Important Historical Projects" in layer
        )

        # Active projects: solid risk-colored markers.
        for _, row in map_df_active.iterrows():
            probability = float(
                row.get("delay_probability", 0)
            )
            risk_level = str(
                row.get("risk", risk(probability))
            ).upper()

            project = row.get(
                "project_name",
                row.get("project_id", "Active Project")
            )

            popup = f"""
            <b>ACTIVE PROJECT</b><br>
            <b>{project}</b><br>
            Project ID: {row.get('project_id','')}<br>
            Type: {row.get('project_type','')}<br>
            State: {row.get('state','')}<br>
            District: {row.get('district','')}<br>
            Delay Probability: {probability:.2f}%<br>
            Risk: {risk_level}<br>
            Updated: {row.get('updated_at','')}
            """

            folium.CircleMarker(
                location=[
                    float(row["latitude"]),
                    float(row["longitude"])
                ],
                radius=11,
                color=risk_color(risk_level),
                fill=True,
                fill_color=risk_color(risk_level),
                fill_opacity=.90,
                tooltip=f"ACTIVE • {project} • {probability:.1f}% • {risk_level}",
                popup=folium.Popup(
                    popup,
                    max_width=360
                )
            ).add_to(active_layer)

        # Historical projects: smaller blue/gray markers, visually separated.
        for _, row in map_df_hist.iterrows():
            probability = row.get(
                "delay_probability",
                np.nan
            )

            if pd.notna(probability):
                probability = float(probability)
                label = str(
                    row.get("risk", "HISTORICAL")
                )
            else:
                probability = 0
                label = "HISTORICAL"

            project = row.get(
                "project_name",
                row.get("project_id", "Historical Project")
            )

            popup = f"""
            <b>HISTORICAL PRIORITY PROJECT</b><br>
            <b>{project}</b><br>
            State: {row.get('state','')}<br>
            District: {row.get('district','')}<br>
            Model/Delay Signal: {probability:.1f}%<br>
            Status: {label}<br>
            Coordinates: {float(row['latitude']):.5f},
            {float(row['longitude']):.5f}
            """

            historical_color = (
                "purple"
                if probability >= 70
                else "orange"
                if probability >= 45
                else "blue"
            )

            folium.CircleMarker(
                location=[
                    float(row["latitude"]),
                    float(row["longitude"])
                ],
                radius=6,
                color=historical_color,
                fill=True,
                fill_color=historical_color,
                fill_opacity=.55,
                tooltip=f"HISTORICAL • {project} • {label}",
                popup=folium.Popup(
                    popup,
                    max_width=340
                )
            ).add_to(historical_layer)

        active_layer.add_to(india_map)
        historical_layer.add_to(india_map)

        folium.LayerControl(
            collapsed=False
        ).add_to(india_map)

        st_folium(
            india_map,
            width=None,
            height=650,
            returned_objects=[]
        )

        st.markdown(
            "🔴 **Active Critical ≥70%** &nbsp;&nbsp; "
            "🟠 **Active High 45–69%** &nbsp;&nbsp; "
            "🔵 **Active Medium 25–44%** &nbsp;&nbsp; "
            "🟢 **Active Low <25%** &nbsp;&nbsp; "
            "🟣 **Historical priority ≥70%** &nbsp;&nbsp; "
            "🟠 **Historical priority 45–69%**"
        )

        st.subheader("Map Summary")

        s1, s2, s3, s4 = st.columns(4)

        s1.metric(
            "Active mapped",
            len(map_df_active)
        )
        s2.metric(
            "Historical mapped",
            len(map_df_hist)
        )
        s3.metric(
            "Active high/critical",
            int(
                (
                    pd.to_numeric(
                        map_df_active.get(
                            "delay_probability",
                            pd.Series(dtype=float)
                        ),
                        errors="coerce"
                    ) >= 45
                ).sum()
            )
        )
        s4.metric(
            "Historical priority",
            len(map_df_hist)
        )

        if active_map.empty:
            st.info(
                "No active projects with valid coordinates. "
                "Add a project through Officer Prediction."
            )

        if historical is not None and historical_map.empty:
            st.warning(
                "Historical dataset does not contain usable latitude/longitude "
                "columns, so historical projects cannot be mapped."
            )

        if not active_map.empty:
            st.subheader("Active Projects on Map")
            st.dataframe(
                map_df_active[
                    [
                        c for c in [
                            "project_id",
                            "project_name",
                            "state",
                            "district",
                            "latitude",
                            "longitude",
                            "delay_probability",
                            "risk"
                        ]
                        if c in map_df_active.columns
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

        if not historical_map.empty:
            st.subheader("Important Historical Projects on Map")
            st.dataframe(
                map_df_hist[
                    [
                        c for c in [
                            "project_id",
                            "project_name",
                            "state",
                            "district",
                            "latitude",
                            "longitude",
                            "delay_probability",
                            "risk"
                        ]
                        if c in map_df_hist.columns
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

# ============================================================
# ALERTS
# ============================================================
elif page == "🚨 Alerts":
    st.title("Alert Center")
    st.caption(
        "Alerts are generated from the same persistent active-project "
        "portfolio used by the Dashboard and GIS."
    )

    active = active_df()

    if active.empty:
        st.info(
            "No active projects have been added. "
            "Save a project from Officer Prediction."
        )
    else:
        active["delay_probability"] = pd.to_numeric(
            active["delay_probability"],
            errors="coerce"
        )

        alerts = active[
            active["delay_probability"] >= 45
        ].sort_values(
            "delay_probability",
            ascending=False
        )

        if alerts.empty:
            st.success(
                "No active project currently exceeds the 45% intervention threshold."
            )
        else:
            for _, row in alerts.iterrows():
                probability = float(
                    row["delay_probability"]
                )
                risk_level = str(
                    row.get("risk", risk(probability))
                ).upper()

                css_class = {
                    "CRITICAL": "risk-critical",
                    "HIGH": "risk-high",
                    "MEDIUM": "risk-medium",
                    "LOW": "risk-low"
                }.get(
                    risk_level,
                    "risk-high"
                )

                st.markdown(
                    f"""
                    <div class="section-card">
                    <b>{risk_level} RISK</b><br><br>
                    <b>{row.get('project_name','Project')}</b><br>
                    Project ID: {row.get('project_id','')}<br>
                    State: {row.get('state','')} •
                    District: {row.get('district','')}<br>
                    Delay Probability:
                    <b>{probability:.2f}%</b><br>
                    Last Updated:
                    {row.get('updated_at','')}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.write(
                    "Recommended response: prioritize the project for "
                    "administrative review and inspect the SHAP factors "
                    "shown in Officer Prediction."
                )

# ============================================================
# ADMINISTRATION / AUDIT
# ============================================================
elif page == "🔐 Administration & Audit":
    st.title("Administration, Security & Audit")

    tabs = st.tabs([
        "Audit Trail",
        "Users",
        "Continuous Learning",
        "Active Portfolio",
        "API Integration"
    ])

    with tabs[0]:
        con = db()

        logs = pd.read_sql_query(
            """SELECT id, username, role, action, details, timestamp
               FROM audit_log
               ORDER BY id DESC
               LIMIT 1000""",
            con
        )

        con.close()

        st.dataframe(
            logs,
            use_container_width=True,
            hide_index=True
        )

    with tabs[1]:
        if can("manage"):
            st.subheader("Create User")

            with st.form("create_user"):
                username = st.text_input("Username")
                password = st.text_input(
                    "Temporary Password",
                    type="password"
                )
                role = st.selectbox(
                    "Role",
                    ["Admin", "Officer", "Analyst", "Viewer"]
                )

                create = st.form_submit_button(
                    "Create User"
                )

            if create:
                if not username.strip() or not password:
                    st.error("Username and password are required.")
                else:
                    try:
                        con = db()
                        con.execute(
                            """INSERT INTO users(
                                   username,password_hash,role,active
                               ) VALUES(?,?,?,1)""",
                            (
                                username.strip(),
                                hash_password(password),
                                role
                            )
                        )
                        con.commit()
                        con.close()

                        audit(
                            "USER_CREATED",
                            username.strip()
                        )

                        st.success(
                            "User created successfully."
                        )
                    except Exception as exc:
                        st.error(
                            f"Could not create user: {exc}"
                        )
        else:
            st.info(
                "Only Admin can create users."
            )

        con = db()

        users = pd.read_sql_query(
            "SELECT username, role, active FROM users ORDER BY username",
            con
        )

        con.close()

        st.dataframe(
            users,
            use_container_width=True,
            hide_index=True
        )

    with tabs[2]:
        st.write(
            "Continuous learning is supervised. A model prediction is NOT "
            "automatically treated as ground truth."
        )

        active = active_df()

        confirmed = (
            0
            if active.empty
            else int(active["actual_outcome"].notna().sum())
        )

        pending = (
            0
            if active.empty
            else int(active["actual_outcome"].isna().sum())
        )

        a, b = st.columns(2)
        a.metric("Confirmed Outcomes", confirmed)
        b.metric("Pending Outcomes", pending)

        if (
            st.session_state.historical_df is not None
            and can("train")
        ):
            if st.button(
                "🔄 Retrain Using Confirmed Historical Outcomes",
                use_container_width=True
            ):
                try:
                    (
                        model,
                        features,
                        metrics,
                        _,
                        _,
                        _
                    ) = train_model(
                        st.session_state.historical_df
                    )

                    st.session_state.model = model
                    st.session_state.features = features
                    st.session_state.metrics = metrics
                    st.session_state.model_version += 1

                    save_model(
                        model,
                        features,
                        metrics,
                        st.session_state.model_version
                    )

                    audit(
                        "CONTINUOUS_RETRAIN",
                        f"Version {st.session_state.model_version}"
                    )

                    st.success(
                        "Model retrained using the expanded confirmed dataset."
                    )

                except Exception as exc:
                    st.error(str(exc))

    with tabs[3]:
        active = active_df()

        if active.empty:
            st.info("No active projects.")
        else:
            st.dataframe(
                active[
                    [
                        c for c in [
                            "project_id",
                            "project_name",
                            "state",
                            "district",
                            "delay_probability",
                            "risk",
                            "actual_outcome",
                            "feedback_added",
                            "created_by",
                            "created_at",
                            "updated_at"
                        ]
                        if c in active.columns
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

            if can("delete"):
                project_to_delete = st.selectbox(
                    "Delete selected active project",
                    active["project_id"].astype(str).tolist()
                )

                if st.button(
                    "🗑 Delete Project",
                    use_container_width=True
                ):
                    delete_active(project_to_delete)
                    st.success(
                        f"{project_to_delete} deleted."
                    )
                    st.rerun()

    with tabs[4]:
        st.subheader("API Integration")

        st.code(
            """GET  /health
POST /predict
GET  /projects
POST /feedback""",
            language="text"
        )

        st.info(
            "The companion FastAPI service can expose prediction, "
            "active-project and feedback endpoints to an existing "
            "land acquisition management system."
        )

        st.caption(
            "For production use: HTTPS, OAuth2/OIDC or enterprise SSO, "
            "PostgreSQL, secrets management, API gateway and proper audit "
            "retention should replace prototype infrastructure."
        )

# ============================================================
# FLASH MESSAGE
# ============================================================
if st.session_state.flash:
    st.toast(
        st.session_state.flash,
        icon="✅"
    )
    st.session_state.flash = None

# ============================================================
# FOOTER
# ============================================================
st.sidebar.divider()
st.sidebar.caption(
    "LandWatch AI • Historical intelligence + supervised ML + "
    "active portfolio + GIS + explainable AI"
)
