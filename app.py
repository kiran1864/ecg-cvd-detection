import os
import tempfile
import pymysql
import streamlit as st
from werkzeug.security import generate_password_hash, check_password_hash
from predict import predict_image   # model loads once; Python caches the import across reruns

st.set_page_config(page_title="ECG CVD Detection", page_icon="🫀", layout="centered")

ALLOWED_EXT = ["jpg", "jpeg", "png"]

REASONS = {
    "Normal": "The ECG shows a well-defined P wave followed by a narrow QRS complex and a normal T wave.",
    "Myocardial Infarction": "The ECG exhibits abnormal Q waves and ST-segment deviations.",
    "History of MI": "The ECG shows persistent pathological Q waves.",
    "Abnormal Heartbeat": "The ECG demonstrates irregular P wave timing.",
}

SUGGESTIONS = {
    "Normal": "Lead a healthy lifestyle by being physically active, consuming a healthy diet, and getting regular health check-ups.",
    "Myocardial Infarction": "Immediately seek medical help, take medication as prescribed, avoid stressful situations, and eat a heart-healthy diet.",
    "History of MI": "Regular follow-up is strongly advised. Adhere to medication, monitor heart conditions, and lead a healthy lifestyle.",
    "Abnormal Heartbeat": "Get checked by a cardiologist for further evaluation. Limit caffeine consumption, avoid stressful situations, and monitor heart rhythm regularly.",
}


# ---------------- Database ----------------
def get_db():
    try:
        cfg = dict(st.secrets["mysql"])   # online database (Streamlit Cloud secrets)
    except Exception:
        cfg = {}                          # no secrets -> use local MySQL
    kwargs = dict(
        host=cfg.get("host", "localhost"),
        port=int(cfg.get("port", 3306)),
        user=cfg.get("user", "root"),
        password=cfg.get("password", "kiran"),
        database=cfg.get("database", "ecg_users"),
        autocommit=True,
    )
    if cfg.get("host"):                   # online database needs a secure connection
        import certifi
        kwargs["ssl_ca"] = certifi.where()
    return pymysql.connect(**kwargs)


def login_user(email, password):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT username, password FROM users WHERE email=%s", (email,))
            row = cur.fetchone()
    finally:
        conn.close()
    if row and check_password_hash(row[1], password):
        return row[0]
    return None


def register_user(username, email, password):
    """Returns an error message, or None on success."""
    if not username or not email or not password:
        return "Please fill in all fields"
    if len(password) < 6:
        return "Password must be at least 6 characters"
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users(username, email, password) VALUES(%s,%s,%s)",
                (username, email, generate_password_hash(password)),
            )
        return None
    except pymysql.err.IntegrityError:
        return "An account with this email already exists"
    finally:
        conn.close()


# ---------------- Pages ----------------
def auth_page():
    st.title("🫀 ECG CVD Detection")
    st.caption("Artificial Neural Network-Based CVD Detection and Classification Using ECG Signal Image Analysis")

    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email").strip().lower()
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")
        if submitted:
            try:
                user = login_user(email, password)
            except pymysql.err.MySQLError as e:
                st.error(f"Database error: {e}")
                return
            if user:
                st.session_state["user"] = user
                st.rerun()
            else:
                st.error("User does not exist or incorrect password")

    with tab_register:
        with st.form("register_form"):
            username = st.text_input("Username").strip()
            email = st.text_input("Email ").strip().lower()
            password = st.text_input("Password ", type="password")
            submitted = st.form_submit_button("Register")
        if submitted:
            try:
                err = register_user(username, email, password)
            except pymysql.err.MySQLError as e:
                st.error(f"Database error: {e}")
                return
            if err:
                st.error(err)
            else:
                st.success("Registration successful! Please log in from the Login tab.")


def home_page():
    col1, col2 = st.columns([4, 1])
    col1.title("🫀 ECG Analysis")
    if col2.button("Logout"):
        st.session_state.pop("user", None)
        st.rerun()
    st.write(f"Welcome, **{st.session_state['user']}**")

    file = st.file_uploader("Upload an ECG image", type=ALLOWED_EXT)
    if file is None:
        return

    st.image(file, caption="Uploaded ECG", use_container_width=True)

    if st.button("Analyze", type="primary"):
        ext = os.path.splitext(file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(file.getbuffer())
            path = tmp.name
        try:
            with st.spinner("Analyzing..."):
                result, confidence = predict_image(path)
        except ValueError:
            st.error("This does not look like an ECG image. Please upload a proper ECG image.")
            return
        finally:
            os.remove(path)

        st.subheader("Result")
        if result == "Normal":
            st.success(f"{result}  ({confidence:.1f}% confidence)")
        else:
            st.warning(f"{result}  ({confidence:.1f}% confidence)")
        st.markdown(f"**Reason:** {REASONS[result]}")
        st.markdown(f"**Suggestion:** {SUGGESTIONS[result]}")
        st.caption("⚠️ This tool is for educational purposes only and is not a medical diagnosis. "
                   "Consult a qualified doctor.")


# ---------------- Router ----------------
if "user" in st.session_state:
    home_page()
else:
    auth_page()