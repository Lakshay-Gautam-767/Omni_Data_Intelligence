"""
Customer Lookup — Flask Backend (ML-Driven Naive Bayes Version)
=================================
Project Structure:
    customer_lookup/
    ├── app.py                  ← this file
    ├── model_training.py       ← model training script
    ├── training_data.csv       ← dataset
    ├── create_issue_table.sql  ← run once in MySQL
    └── templates/
        └── index.html
"""

import re
import json
import pickle
from datetime import datetime
from flask import Flask, request, jsonify, render_template

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)

try:
    import mysql.connector
except ImportError:
    raise SystemExit("Run: pip install mysql-connector-python scikit-learn")

# ============================================================
#  CONFIG — change only these
# ============================================================
DB_CONFIG = {
    "host":     "localhost",
    "user":     "root",
    "password": "123456",
    "database": "customers_db",
}
CUSTOMERS_TABLE = "customers"
ISSUES_TABLE    = "issues"

PII_COLUMN_MAP = {
    "PHONE":    "phone",
    "EMAIL":    "email",
    "ACCOUNT":  "account_number",
    "CARD":     "card_number",
    "AADHAAR":  "aadhaar_number",
    "PAN":      "pan_number",
    "IFSC":     "ifsc_code",
    "PIN_CODE": "pincode",
}

NAME_COLUMNS = ["name", "full_name", "customer_name"]
ID_COLUMNS   = ["id", "customer_id", "cust_id"]

# ── Common English words / stop-phrases to EXCLUDE from name detection ──
NON_NAME_WORDS = {
    "hi", "hello", "hey", "dear", "sir", "madam", "team", "support",
    "customer", "care", "service", "agent", "representative",
    "please", "thank", "thanks", "regarding", "reaching", "attention",
    "matter", "resolution", "callback", "call", "back", "message",
    "time", "assistance", "forward", "hearing", "soon", "unable",
    "answer", "immediately", "feel", "free", "try", "again", "little",
    "later", "leave", "short", "will", "get", "possible", "look",
    "issue", "problem", "error", "payment", "refund", "delivery",
    "technical", "product", "inquiry", "order", "account", "billing",
    "discuss", "work", "toward", "whenever", "have", "some",
}
# ============================================================


# ── NLP & ML Classifier ───────────────────────────────────────────────────
_stop_words = set(stopwords.words('english'))
_stemmer    = PorterStemmer()

# Preprocess function zaroori hai taaki vectorizer unpickle hote waqt isko dhoond sake
def _preprocess(text: str) -> list:
    text   = text.lower()
    tokens = re.findall(r'\b[a-z]+\b', text)
    tokens = [t for t in tokens if t not in _stop_words]
    tokens = [_stemmer.stem(t) for t in tokens]
    return tokens

# Trained models ko system start par memory mein load karna
print("Booting ML Engine, Boss...")
try:
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('nb_model.pkl', 'rb') as f:
        nb_classifier = pickle.load(f)
    print("ML Models loaded successfully. Ready for classification.")
except FileNotFoundError:
    print("[ERROR] Model files not found! Please run model_training.py first.")
    vectorizer = None
    nb_classifier = None

def classify_issue(text: str) -> str:
    """Classify using trained Naive Bayes model."""
    if not vectorizer or not nb_classifier:
        return "Unknown (Model Not Loaded)"
    
    vec_text = vectorizer.transform([text])
    
    if vec_text.nnz == 0:
        return "Unknown"
    
    prediction = nb_classifier.predict(vec_text)
    return prediction[0]


# ── Name Extractor ────────────────────────────────────────────────────────
_NAME_INTRO = re.compile(
    r"(?:my name is|i am|this is|i'm|myself|name\s*[:\-]\s*)"
    r"\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})",
    re.IGNORECASE
)
_SALUTATION_NAME = re.compile(
    r"(?:hi|hello|hey)[,\s]+(?:i(?:'m| am)\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})",
    re.IGNORECASE
)
_PROPER_NAME = re.compile(r'\b([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20}){1,3})\b')


def extract_names_from_text(text: str) -> list:
    candidates = []
    seen = set()

    def add(name: str):
        name = name.strip()
        parts = name.split()
        if len(parts) < 2:
            return
        if any(p.lower() in NON_NAME_WORDS for p in parts):
            return
        key = name.lower()
        if key not in seen:
            seen.add(key)
            candidates.append(name)

    for m in _NAME_INTRO.finditer(text):
        add(m.group(1))

    for m in _SALUTATION_NAME.finditer(text):
        add(m.group(1))

    for m in _PROPER_NAME.finditer(text):
        add(m.group(1))

    return candidates


# ── PII Detection ─────────────────────────────────────────────────────────
PATTERNS = {
    "EMAIL":    re.compile(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}'),
    "CARD":     re.compile(r'\b(?:\d[ \-]*?){13,16}\b'),
    "AADHAAR":  re.compile(r'\b\d{4}\s?\d{4}\s?\d{4}\b'),
    "PAN":      re.compile(r'\b[A-Z]{5}\d{4}[A-Z]\b'),
    "IFSC":     re.compile(r'\b[A-Z]{4}0[A-Z0-9]{6}\b'),
    "ACCOUNT":  re.compile(r'\b\d{9,18}\b'),
    "PHONE":    re.compile(r'(\+?\d{1,3}[-.\s]?)?\(?\d{3,5}\)?[-.\s]?\d{3}[-.\s]?\d{3,4}\b'),
    "PIN_CODE": re.compile(r'\b\d{6}\b'),
    "URL":      re.compile(r'https?://\S+|www\.\S+'),
}
PII_ORDER = ["EMAIL", "CARD", "AADHAAR", "PAN", "IFSC", "ACCOUNT", "PHONE", "PIN_CODE"]
MASK_TAGS = {
    "EMAIL": "[EMAIL]", "CARD": "[CARD]", "AADHAAR": "[AADHAAR]",
    "PAN": "[PAN]", "IFSC": "[IFSC]", "ACCOUNT": "[ACCOUNT]",
    "PHONE": "[PHONE]", "PIN_CODE": "[PINCODE]", "URL": "[URL]",
}


def find_pii(text: str) -> list:
    found = []
    for t in PII_ORDER:
        for m in PATTERNS[t].finditer(text):
            found.append({"type": t, "value": m.group()})
    return found


def mask_text(text: str) -> str:
    out = text
    for k in PII_ORDER:
        out = PATTERNS[k].sub(MASK_TAGS[k], out)
    return out


# ── DB Helpers ────────────────────────────────────────────────────────────
def get_db():
    return mysql.connector.connect(**DB_CONFIG)


def normalize(pii_type: str, value: str) -> str:
    if pii_type in ("PHONE", "ACCOUNT", "CARD", "AADHAAR", "PIN_CODE"):
        cleaned = re.sub(r'\D', '', value)
        if pii_type == "PHONE" and len(cleaned) > 10:
            cleaned = cleaned[-10:]
        return cleaned
    return value.strip()


def row_to_dict(cursor, row) -> dict:
    return dict(zip([d[0] for d in cursor.description], row))


def lookup_by_pii(cursor, pii_type: str, raw_value: str):
    col = PII_COLUMN_MAP.get(pii_type)
    if not col:
        return None
    val = normalize(pii_type, raw_value)
    if not val:
        return None
    try:
        cursor.execute(
            f"SELECT * FROM {CUSTOMERS_TABLE} WHERE {col} = %s LIMIT 1", (val,))
        row = cursor.fetchone()
        return row_to_dict(cursor, row) if row else None
    except mysql.connector.Error:
        return None


def lookup_by_full_name(cursor, full_name: str) -> list:
    results, seen = [], set()
    for col in NAME_COLUMNS:
        try:
            cursor.execute(
                f"SELECT * FROM {CUSTOMERS_TABLE} WHERE {col} LIKE %s LIMIT 10",
                (f"%{full_name}%",))
            for row in cursor.fetchall():
                d   = row_to_dict(cursor, row)
                key = json.dumps(d, sort_keys=True, default=str)
                if key not in seen:
                    seen.add(key)
                    results.append(d)
        except mysql.connector.Error:
            pass
    return results


def lookup_by_single_word(cursor, word: str) -> list:
    results, seen = [], set()
    for col in NAME_COLUMNS:
        try:
            cursor.execute(
                f"SELECT * FROM {CUSTOMERS_TABLE} WHERE {col} LIKE %s LIMIT 5",
                (f"%{word}%",))
            for row in cursor.fetchall():
                d   = row_to_dict(cursor, row)
                key = json.dumps(d, sort_keys=True, default=str)
                if key not in seen:
                    seen.add(key)
                    results.append(d)
        except mysql.connector.Error:
            pass
    return results


def search_customers(cursor, query: str):
    results, seen = [], set()
    match_method = "none"
    confidence   = "low"

    def add(record):
        if record:
            key = json.dumps(record, sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                results.append(record)

    for item in find_pii(query):
        r = lookup_by_pii(cursor, item["type"], item["value"])
        if r:
            add(r)

    if results:
        return results, "pii_exact", "high"

    names_found = extract_names_from_text(query)
    for full_name in names_found:
        for r in lookup_by_full_name(cursor, full_name):
            add(r)

    if results:
        return results, f"full_name:{names_found[0] if names_found else '?'}", "high"

    cleaned = mask_text(query)
    for tag in MASK_TAGS.values():
        cleaned = cleaned.replace(tag, " ")

    candidate_words = [
        w.strip(".,;:!?\"'()")
        for w in cleaned.split()
        if len(w.strip(".,;:!?\"'()")) >= 3
        and w.strip(".,;:!?\"'()").lower() not in NON_NAME_WORDS
        and w.strip(".,;:!?\"'()").lower() not in _stop_words
    ]

    for word in candidate_words:
        hits = lookup_by_single_word(cursor, word)
        if len(hits) == 1:
            add(hits[0])
            if results:
                return results, f"single_word:{word}", "medium"

    return results, "none", "low"


def get_customer_name(record: dict) -> str:
    for col in NAME_COLUMNS:
        if record.get(col):
            return str(record[col])
    return "Unknown"


def get_customer_id(record: dict):
    for col in ID_COLUMNS:
        if record.get(col) is not None:
            return record[col]
    return None


def save_issue(cursor, conn, customer_name: str, customer_id, issue: str, query_text: str):
    try:
        cursor.execute(
            f"""INSERT INTO {ISSUES_TABLE} (customer_id, name, issue, query_text)
                VALUES (%s, %s, %s, %s)""",
            (customer_id, customer_name, issue, query_text)
        )
        conn.commit()
        return cursor.lastrowid
    except mysql.connector.Error as e:
        print(f"[WARN] Could not save issue: {e}")
        return None


# ── Flask App ─────────────────────────────────────────────────────────────
app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/lookup", methods=["POST"])
def api_lookup():
    body  = request.get_json(force=True)
    query = body.get("query", "").strip()

    if not query:
        return jsonify({"customers": [], "issue": "Unknown", "error": "Empty query"})

    detected_issue = classify_issue(query)
    detected_names = extract_names_from_text(query)

    try:
        conn   = get_db()
        cursor = conn.cursor()
    except mysql.connector.Error as e:
        return jsonify({"customers": [], "issue": detected_issue,
                        "error": f"DB connect failed: {e}"})

    customers, match_method, confidence = search_customers(cursor, query)
    saved_issues = []
    should_save  = confidence in ("high", "medium")

    for c in customers:
        cname  = get_customer_name(c)
        cid    = get_customer_id(c)
        row_id = save_issue(cursor, conn, cname, cid, detected_issue, query) if should_save else None
        saved_issues.append(row_id)
        c["ISSUE"] = detected_issue

    matched_by = []
    for c in customers:
        triggered = []
        for pii_type, col in PII_COLUMN_MAP.items():
            if col not in c:
                continue
            for item in find_pii(query):
                if item["type"] == pii_type:
                    norm   = normalize(pii_type, item["value"])
                    stored = str(c.get(col, ""))
                    if norm and norm in stored:
                        triggered.append(col)
        for name_col in NAME_COLUMNS:
            if name_col in c:
                val = str(c.get(name_col, "")).lower()
                for full_name in detected_names:
                    if full_name.lower() in val:
                        triggered.append(name_col)
        matched_by.append(list(set(triggered)))

    cursor.close()
    conn.close()

    return jsonify({
        "customers":      customers,
        "issue":          detected_issue,
        "query":          query,
        "matched_by":     matched_by,
        "saved_issues":   saved_issues,
        "match_method":   match_method,
        "confidence":     confidence,
        "detected_names": detected_names,
        "saved":          should_save,
    })


@app.route("/api/issues", methods=["GET"])
def api_issues():
    try:
        conn   = get_db()
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT id, customer_id, name, issue, query_text, created_at "
            f"FROM {ISSUES_TABLE} ORDER BY created_at DESC LIMIT 200")
        rows = [row_to_dict(cursor, r) for r in cursor.fetchall()]
        cursor.close()
        conn.close()
        for r in rows:
            if isinstance(r.get("created_at"), datetime):
                r["created_at"] = r["created_at"].strftime("%Y-%m-%d %H:%M:%S")
        return jsonify({"issues": rows})
    except mysql.connector.Error as e:
        return jsonify({"issues": [], "error": str(e)})


@app.route("/api/classify", methods=["POST", "GET"])
def api_classify():
    if request.method == "GET":
        text = request.args.get("text", "").strip()
    else:
        data = request.get_json(force=True)
        text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "Missing text"}), 400
    names = extract_names_from_text(text)
    return jsonify({"class": classify_issue(text), "detected_names": names})


# ── Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Customer Lookup + ML Naive Bayes Classifier Activated")
    print("=" * 60)
    print(f"  DB      : {DB_CONFIG['database']}@{DB_CONFIG['host']}")
    print(f"  Tables  : {CUSTOMERS_TABLE}  +  {ISSUES_TABLE}")
    print(f"  URL     : http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host="0.0.0.0", port=5000)