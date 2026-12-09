# ============================================================
#  StreamMyMood — app.py  v13.3  (Netflix IL | Rich-Feature Random Forest | GA4 | Supabase)
# ============================================================
#  לפני ההרצה הראשונה:  py prepare_catalog.py
#  הרצה:                 py -m streamlit run app.py
# ============================================================

import os
import re
import html
import json
import time
import uuid
import base64
import gc
import ctypes
import threading
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import pytz
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

try:
    from supabase import create_client
except ImportError:          # בלי החבילה האפליקציה עובדת עם הקובץ המקומי בלבד
    create_client = None

st.set_page_config(page_title="StreamMyMood", page_icon="🎬", layout="wide", initial_sidebar_state="collapsed")

# ------------------------------------------------------------
# קבצים
# ------------------------------------------------------------
PREPARED_FILE = "catalog_prepared.pkl"
MODEL_FILE = "streammymood_netflix_rf.pkl"
FEEDBACK_FILE = "feedback_training.csv"
FEEDBACK_COLUMNS = ["timestamp", "content_id", "title", "label",
                    "time_available", "watching_with", "mood", "review_importance", "discovery"]
FEEDBACK_WEIGHT = 8.0          # פידבק אמיתי של משתמש שווה פי 8 משורת אימון ראשונית
INTRO_SECONDS = 3.5          # משך מסך הטעינה (אנימציית קלאפר)

LOGO_CANDIDATES = ["logo_netflix.png", "jpeg (1).jpg", "logo - StreamMyMood.png"]
BG_CANDIDATES = ["background_netflix.jpg", "background_netflix.png", "jpeg.jpg", "background.png"]

RED, RED_DARK, BLACK = "#E50914", "#B20710", "#0B0B0B"

# ------------------------------------------------------------
# Google Analytics 4
#  סדר עדיפויות: st.secrets["GA_MEASUREMENT_ID"] -> משתנה סביבה GA_MEASUREMENT_ID -> הערך כאן.
#  לוקאלי:           .streamlit/secrets.toml  ->  GA_MEASUREMENT_ID = "G-ABC123XYZ"
#  Streamlit Cloud:  App settings -> Secrets ->  אותה שורה
#  כל עוד נשאר G-XXXXXXXXXX, המעקב כבוי ולא נשלח כלום.
#  GA_DEBUG=1 (secrets או משתנה סביבה) מציג את האירועים ב-DebugView של GA4.
# ------------------------------------------------------------
GA_MEASUREMENT_ID = "G-XXXXXXXXXX"


def _setting(name, default=None):
    try:
        val = st.secrets.get(name)
        if val:
            return str(val).strip()
    except Exception:
        pass  # אין secrets.toml: זה תקין
    return (os.getenv(name) or default or "").strip()


GA_MEASUREMENT_ID = _setting("GA_MEASUREMENT_ID", GA_MEASUREMENT_ID)
GA_ENABLED = bool(re.fullmatch(r"G-[A-Z0-9]{4,}", GA_MEASUREMENT_ID)) and GA_MEASUREMENT_ID != "G-XXXXXXXXXX"
GA_DEBUG = _setting("GA_DEBUG", "0") in ("1", "true", "True")

# ------------------------------------------------------------
# Supabase: אחסון קבוע של הפידבק (ב-Streamlit Cloud הדיסק נמחק בכל הפעלה מחדש)
#  secrets.toml / App settings -> Secrets:
#     SUPABASE_URL = "https://xxxx.supabase.co"
#     SUPABASE_KEY = "eyJ..."            (anon public key)
#     SUPABASE_TABLE = "netflix_feedback" (אופציונלי)
#  בלי מפתחות, או כשיש תקלת רשת, הכול נשמר ונקרא מ-feedback_training.csv
# ------------------------------------------------------------
SUPABASE_URL = _setting("SUPABASE_URL")
SUPABASE_KEY = _setting("SUPABASE_KEY")
SUPABASE_TABLE = _setting("SUPABASE_TABLE", "netflix_feedback")
SUPABASE_PAGE = 1000          # PostgREST מחזיר עד 1000 שורות לבקשה, ולכן קוראים בעמודים


def file_b64(candidates):
    for path in candidates:
        if os.path.exists(path):
            mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
            with open(path, "rb") as f:
                return f"data:{mime};base64," + base64.b64encode(f.read()).decode()
    return None


LOGO_SRC = file_b64(LOGO_CANDIDATES)
BG_SRC = file_b64(BG_CANDIDATES)
PLACEHOLDER = ("data:image/svg+xml;utf8," +
               "<svg xmlns='http://www.w3.org/2000/svg' width='300' height='420'>"
               "<rect width='100%25' height='100%25' fill='%23141414'/>"
               "<text x='50%25' y='50%25' fill='%23E50914' font-size='26' font-family='Arial' "
               "font-weight='bold' text-anchor='middle'>StreamMyMood</text></svg>")


def logo_html(width=560):
    if LOGO_SRC:
        return (f'<div style="text-align:center;margin-bottom:0.4rem"><img src="{LOGO_SRC}" width="{width}" '
                f'style="max-width:88vw;display:block;margin:0 auto;filter:drop-shadow(0 6px 22px rgba(229,9,20,0.35))"/></div>')
    return f'<div style="text-align:center;font-size:2.6rem;font-weight:900;color:{RED}">StreamMyMood</div>'


bg_css = ""
if BG_SRC:
    bg_css = f"""
  background-image: url("{BG_SRC}") !important;
  background-size: cover !important;
  background-position: center top !important;
  background-attachment: fixed !important;
"""

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Assistant:wght@400;600;700;800&display=swap');
html, body, * {{ font-family: 'Assistant', Arial, sans-serif !important; direction: rtl !important; box-sizing: border-box; }}
.stApp, [data-testid="stAppViewContainer"] {{ {bg_css} background-color: {BLACK} !important; min-height: 100vh; color: white !important; }}
[data-testid="stAppViewContainer"]::before {{ content: ''; position: fixed; inset: 0; background: linear-gradient(180deg, rgba(0,0,0,0.78) 0%, rgba(11,11,11,0.86) 60%, rgba(0,0,0,0.94) 100%); pointer-events: none; z-index: 0; }}
[data-testid="stVerticalBlock"] > div {{ display: flex !important; flex-direction: column !important; align-items: center !important; width: 100% !important; }}
div[data-testid="stRadio"], div[data-testid="stRadio"] > div {{ width: 100% !important; display: flex !important; flex-direction: column !important; align-items: center !important; }}
[data-testid="stHeader"] {{ background: transparent !important; }}
section[data-testid="stSidebar"] {{ display: none !important; }}
#MainMenu, footer, header {{ visibility: hidden; }}
.block-container {{ padding-top: 1.2rem !important; max-width: 1180px !important; margin: 0 auto !important; position: relative; z-index: 1; }}
h1,h2,h3,p,label,div,span {{ color: white !important; }}

.stButton {{ display: flex !important; justify-content: center !important; width: 100% !important; }}
.stButton > button {{ background: linear-gradient(135deg, {RED_DARK}, {RED}) !important; color: white !important; border: 1px solid rgba(255,255,255,0.18) !important; border-radius: 6px !important; padding: 0.75rem 2.8rem !important; font-size: 1.05rem !important; font-weight: 800 !important; min-width: 260px !important; transition: all 0.2s !important; box-shadow: 0 4px 18px rgba(229,9,20,0.35) !important; direction: rtl !important; }}
.stButton > button:hover {{ background: {RED} !important; transform: translateY(-2px) scale(1.02) !important; box-shadow: 0 6px 26px rgba(229,9,20,0.55) !important; }}

div[data-testid="stRadio"] > label {{ display: none !important; }}
div[data-testid="stRadio"] > div {{ display: flex !important; flex-direction: column !important; gap: 0.55rem !important; width: 100% !important; }}
div[data-testid="stRadio"] input {{ display: none !important; }}
div[data-testid="stRadio"] label {{ background: rgba(20,20,20,0.78) !important; border: 1.5px solid rgba(255,255,255,0.16) !important; border-radius: 8px !important; padding: 0.85rem 2rem !important; width: 520px !important; max-width: 88vw !important; cursor: pointer !important; transition: all 0.2s !important; text-align: center !important; font-size: 1.05rem !important; font-weight: 600 !important; direction: rtl !important; display: flex !important; align-items: center !important; justify-content: center !important; min-height: 54px !important; }}
div[data-testid="stRadio"] label:hover {{ background: rgba(229,9,20,0.22) !important; border-color: rgba(229,9,20,0.7) !important; }}
div[data-testid="stRadio"] label[data-checked="true"], div[data-testid="stRadio"] label:has(input:checked) {{ background: rgba(178,7,16,0.6) !important; border-color: {RED} !important; font-weight: 800 !important; }}

.prog-outer {{ display: flex; justify-content: center; width: 100%; margin: 0.3rem 0 1.8rem 0; }}
.prog-wrap {{ background: rgba(255,255,255,0.12); border-radius: 4px; height: 5px; width: 560px; max-width: 88vw; }}
.prog-fill {{ background: linear-gradient(90deg, {RED_DARK}, {RED}); height: 5px; border-radius: 4px; transition: width 0.4s ease; box-shadow: 0 0 10px rgba(229,9,20,0.6); }}

.movie-card {{ background: rgba(18,18,18,0.88); border: 1px solid rgba(255,255,255,0.08); border-radius: 10px; padding: 0.85rem; transition: transform 0.2s, box-shadow 0.2s, border-color 0.2s; text-align: right; direction: rtl; height: 100%; display: flex; flex-direction: column; }}
.movie-card:hover {{ transform: translateY(-5px); box-shadow: 0 10px 30px rgba(229,9,20,0.3); border-color: rgba(229,9,20,0.55); }}
.movie-poster {{ width: 100%; border-radius: 6px; margin-bottom: 0.65rem; object-fit: cover; height: 300px; background: #141414; display: block; }}
/* גבהים קבועים לכל חלק בכרטיסייה, כדי שכל ארבע הכרטיסיות יהיו מיושרות בדיוק */
.movie-title {{ font-size: 1.02rem !important; font-weight: 800 !important; margin-bottom: 0.2rem !important; line-height: 1.3 !important; height: 2.6em; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }}
.movie-meta {{ font-size: 0.8rem !important; color: rgba(255,255,255,0.62) !important; margin-bottom: 0.35rem !important; line-height: 1.35 !important; height: 2.7em; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }}
.badge-row {{ display: flex; flex-wrap: wrap; align-content: flex-start; gap: 0.3rem; margin-bottom: 0.4rem; height: 3.5rem; overflow: hidden; }}
.age-badge {{ font-size: 0.72rem !important; font-weight: 800 !important; padding: 0.12rem 0.5rem; border-radius: 3px; border: 1px solid; }}
.age-family {{ color: #7CFC9A !important; border-color: #7CFC9A; }}
.age-teen   {{ color: #FFC857 !important; border-color: #FFC857; }}
.age-adult  {{ color: #FF5A5F !important; border-color: #FF5A5F; }}
.age-nr     {{ color: #B3B3B3 !important; border-color: #6b6b6b; }}
.genre-chip {{ font-size: 0.72rem !important; padding: 0.12rem 0.5rem; border-radius: 3px; background: rgba(229,9,20,0.16); border: 1px solid rgba(229,9,20,0.45); }}
.movie-stars {{ color: #FFD700 !important; font-size: 0.9rem; margin-bottom: 0.35rem; height: 1.5em; white-space: nowrap; overflow: hidden; }}
/* כפתורים בתוך עמודות (מתאים לי): ברוחב הכרטיסייה בדיוק */
[data-testid="stColumn"] .stButton > button, [data-testid="column"] .stButton > button {{ min-width: 0 !important; width: 100% !important; padding: 0.6rem 0.5rem !important; margin-top: 0.5rem !important; }}
.movie-overview {{ font-size: 0.82rem !important; color: rgba(255,255,255,0.82) !important; height: 104px; overflow-y: auto; line-height: 1.55; margin-bottom: 0.6rem; padding-left: 4px; }}
.card-actions {{ display: flex; flex-direction: column; gap: 0.4rem; margin-top: auto; }}
.card-actions a {{ display: block; text-align: center; text-decoration: none !important; font-size: 0.86rem; font-weight: 800; padding: 0.5rem 0.4rem; border-radius: 4px; transition: all 0.15s; }}
.btn-watch {{ background: {RED}; color: white !important; }}
.btn-watch:hover {{ background: {RED_DARK}; }}
.btn-trailer {{ background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.28); color: white !important; }}
.btn-trailer:hover {{ background: rgba(255,255,255,0.2); }}

.smm-overlay {{ position: fixed; inset: 0; z-index: 999990; display: flex; flex-direction: column; align-items: center; justify-content: center; {bg_css} background-color: {BLACK} !important; }}
.smm-overlay::before {{ content: ''; position: absolute; inset: 0; background: rgba(0,0,0,0.82); z-index: -1; }}
.overlay-texts {{ position: relative; height: 2.4rem; width: 100%; margin-top: 0.6rem; }}
.overlay-texts .loading-txt {{ position: absolute; left: 0; right: 0; margin: 0 !important; opacity: 0; animation: smmText 3.6s infinite; }}
.overlay-texts .t2 {{ animation-delay: 1.2s; }}
.overlay-texts .t3 {{ animation-delay: 2.4s; }}
@keyframes smmText {{ 0% {{ opacity: 0; }} 6%, 30% {{ opacity: 1; }} 36%, 100% {{ opacity: 0; }} }}
.clap-wrap {{ display: flex; flex-direction: column; align-items: center; padding: 2.2rem 0 0.4rem; }}
.clap {{ font-size: 6.5rem; line-height: 1; display: inline-block; transform-origin: 20% 85%; animation: smmClap 0.9s ease-in-out infinite; filter: drop-shadow(0 0 22px rgba(229,9,20,0.6)); }}
@keyframes smmClap {{ 0%, 100% {{ transform: rotate(0deg) scale(1); }} 35% {{ transform: rotate(-16deg) scale(1.04); }} 55% {{ transform: rotate(3deg) scale(0.97); }} 70% {{ transform: rotate(0deg) scale(1); }} }}
.clap-dots span {{ display: inline-block; width: 9px; height: 9px; margin: 0 4px; border-radius: 50%; background: {RED}; animation: smmDot 1.2s infinite ease-in-out; }}
.clap-dots span:nth-child(2) {{ animation-delay: 0.2s; }}
.clap-dots span:nth-child(3) {{ animation-delay: 0.4s; }}
@keyframes smmDot {{ 0%, 80%, 100% {{ opacity: 0.25; transform: scale(0.8); }} 40% {{ opacity: 1; transform: scale(1.2); }} }}
.loading-txt {{ font-size: 1.15rem !important; color: rgba(255,255,255,0.88) !important; margin-top: 1rem !important; font-weight: 600 !important; text-align: center; }}
.center {{ text-align: center !important; }}
.big {{ font-size: 1.6rem !important; font-weight: 800 !important; }}
.sub {{ font-size: 1.15rem !important; color: rgba(255,255,255,0.78) !important; line-height: 1.7; }}
/* רכיבי HTML בגובה 0 (Google Analytics) יוצאים מהפריסה, בלי רווח */
.element-container:has(iframe[height="0"]), div[data-testid="stElementContainer"]:has(iframe[height="0"]) {{ position: absolute !important; width: 0 !important; height: 0 !important; overflow: hidden !important; margin: 0 !important; padding: 0 !important; }}
.note {{ text-align: center; font-size: 0.92rem !important; color: rgba(255,255,255,0.6) !important; margin-bottom: 1rem; }}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# שאלון
# ------------------------------------------------------------
QUESTION_TEXTS = {
    "time_available": "כמה זמן פנוי יש לך לצפייה?",
    "watching_with": "עם מי את/ה נמצא?",
    "mood": "מה המצב רוח שלך כרגע?",
    "review_importance": "עד כמה חשובות לך ביקורות?",
    "discovery": "מה בא לך לגלות הערב?",
}
QUESTION_ORDER = ["time_available", "watching_with", "mood", "review_importance", "discovery"]
REVIEWS_STRICT = "חשובות מאוד!"
SURPRISE = "תפתיעו אותי"
HIT = "להיט שכולם מדברים עליו"
GEM = "פנינה נסתרת שלא הרבה מכירים"
DISCOVERY_WEIGHT = 0.15
EXPLOIT_POOL = 30     # 3 כרטיסים מוגרלים מתוך 30 המתאימים ביותר
EXPLORE_POOL = 150
KNOWN_VOTES = 1000
LANG_BONUS = 0.05     # עדיפות קלה לתוכן באנגלית או בעברית
MIN_RATING_STRICT, MIN_VOTES_STRICT = 7.0, 50

AGE_FAMILY, AGE_TEEN, AGE_ADULT, AGE_NR = "לכל המשפחה", "נוער 13+", "מבוגרים 16+", "לא מדורג"
AGE_CLASS = {AGE_FAMILY: "age-family", AGE_TEEN: "age-teen", AGE_ADULT: "age-adult", AGE_NR: "age-nr"}

SESSION_KEYS = ["screen", "q_index", "answers", "seen_ids", "ranked", "liked", "current_batch", "note", "model_sig",
                "batch_number"]


# ------------------------------------------------------------
# Google Analytics 4: הטמעה ואירועים
# ------------------------------------------------------------
# Streamlit מריץ HTML של רכיבים בתוך iframe (מאותו origin), ולכן הסקריפט נכתב ל-<head> של חלון האב.
# שומר (guard) לפי id מבטיח שהתגית נטענת פעם אחת לכל טעינת עמוד, ולא בכל st.rerun().
# כל אירוע נכנס לתור ב-session_state ונשלח בריצה הבאה. הסיבה: st.rerun() עוצר את הסקריפט מיד,
# ורכיב שנוצר לפני rerun לא מגיע לדפדפן.
_GA_INIT_JS = """
window.dataLayer = window.dataLayer || [];
function gtag(){dataLayer.push(arguments);}
window.gtag = gtag;
gtag('js', new Date());
gtag('config', '__GA_ID__', __GA_CONFIG__);
window.smmTrackLink = function(a, e) {
  if (e) { if (e.__smmSent) return; e.__smmSent = true; }
  try {
    gtag('event', a.getAttribute('data-ga-event'), {
      content_id: a.getAttribute('data-content-id') || '',
      title: a.getAttribute('data-title') || '',
      transport_type: 'beacon'
    });
  } catch (err) {}
};
/* האזנה מרכזית לקליקים (capture), למקרה ש-onclick מוסר מה-HTML ע"י Streamlit. smmTrackLink מונע ספירה כפולה */
document.addEventListener('click', function(e) {
  var a = e.target && e.target.closest ? e.target.closest('a[data-ga-event]') : null;
  if (a) window.smmTrackLink(a, e);
}, true);
"""


def _clean_param(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v
    return str(v if v is not None else "")[:100]     # GA4: ערכי פרמטרים עד 100 תווים


def track_event(event_name, params_dict=None):
    """מכניס אירוע GA4 לתור. הוא נשלח בריצה הבאה דרך render_analytics(). בלי מידע אישי מזהה."""
    if not GA_ENABLED:
        return
    params = {str(k)[:40]: _clean_param(v) for k, v in (params_dict or {}).items()}
    st.session_state.setdefault("_ga_queue", []).append({"name": event_name[:40], "params": params})


def render_analytics():
    """רכיב בגובה 0: טוען את gtag.js לחלון האב (פעם אחת) ושולח את האירועים שבתור."""
    if not GA_ENABLED:
        return
    queue = st.session_state.get("_ga_queue", [])
    if st.session_state.get("_ga_loaded") and not queue:
        return
    config = {"app_name": "StreamMyMood", "send_page_view": True}
    if GA_DEBUG:
        config["debug_mode"] = True
    init_js = _GA_INIT_JS.replace("__GA_ID__", GA_MEASUREMENT_ID).replace("__GA_CONFIG__", json.dumps(config))
    events_js = json.dumps([{"name": e["name"], "params": json.dumps(e["params"])} for e in queue])
    safe = lambda s: s.replace("</", "<\\/")
    components.html(f"""<script>
(function() {{
  var p = window.parent;
  if (!p || !p.document) return;
  var d = p.document;
  if (!d.getElementById('smm-ga4-loader')) {{
    var s1 = d.createElement('script');
    s1.id = 'smm-ga4-loader'; s1.async = true;
    s1.src = 'https://www.googletagmanager.com/gtag/js?id={GA_MEASUREMENT_ID}';
    d.head.appendChild(s1);
    var s2 = d.createElement('script');
    s2.id = 'smm-ga4-init';
    s2.text = {safe(json.dumps(init_js))};
    d.head.appendChild(s2);
  }}
  var events = {safe(events_js)};
  events.forEach(function(ev) {{
    try {{ p.gtag('event', ev.name, p.JSON.parse(ev.params)); }} catch (err) {{}}
  }});
}})();
</script><!-- {uuid.uuid4().hex} -->""", height=0)
    st.session_state["_ga_loaded"] = True
    st.session_state["_ga_queue"] = []


# ------------------------------------------------------------
# נתונים
# ------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_bundle(mtime):
    b = joblib.load(PREPARED_FILE)
    b["id_to_idx"] = {cid: i for i, cid in enumerate(b["catalog"]["id"])}
    return b


def migrate_feedback_file():
    """קובץ פידבק בפורמט הישן (v12, קטלוג כאן) נשמר בצד, כדי שלא יתערבב עם המבנה החדש."""
    if not os.path.exists(FEEDBACK_FILE):
        return
    try:
        cols = pd.read_csv(FEEDBACK_FILE, nrows=0).columns.tolist()
    except Exception:
        cols = []
    if "content_id" not in cols or "label" not in cols:
        backup = "feedback_training_v12_backup.csv"
        if os.path.exists(backup):
            backup = f"feedback_training_v12_backup_{int(time.time())}.csv"
        os.replace(FEEDBACK_FILE, backup)


@st.cache_resource(show_spinner=False)
def get_supabase():
    """לקוח Supabase יחיד לכל השרת, או None אם אין מפתחות או חבילה."""
    if not (create_client and SUPABASE_URL and SUPABASE_KEY):
        return None
    try:
        return create_client(SUPABASE_URL, SUPABASE_KEY)
    except Exception as e:
        print(f"[supabase] connection failed, using local CSV: {e}")
        return None


def _local_signature():
    if not os.path.exists(FEEDBACK_FILE):
        return "local-0"
    return f"local-{os.path.getsize(FEEDBACK_FILE)}-{os.path.getmtime(FEEDBACK_FILE):.0f}"


@st.cache_data(ttl=60, show_spinner=False)
def feedback_signature():
    """חתימה שמשתנה כשנוסף פידבק. המודל מתאמן מחדש בתחילת סבב כשהיא משתנה."""
    sb = get_supabase()
    if sb is not None:
        try:
            res = sb.table(SUPABASE_TABLE).select("id", count="exact").limit(1).execute()
            return f"sb-{res.count or 0}"
        except Exception as e:
            print(f"[supabase] count failed, using local CSV: {e}")
    return _local_signature()


def _load_local_feedback():
    if not os.path.exists(FEEDBACK_FILE):
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)
    try:
        return pd.read_csv(FEEDBACK_FILE, dtype={"content_id": str}, encoding="utf-8-sig")
    except Exception:
        return pd.DataFrame(columns=FEEDBACK_COLUMNS)


@st.cache_data(ttl=60, show_spinner=False)
def load_feedback():
    """כל הפידבק: מ-Supabase (בעמודים של 1000 שורות), ואם אין חיבור, מה-CSV המקומי."""
    fb = None
    sb = get_supabase()
    if sb is not None:
        try:
            rows, start = [], 0
            while True:
                res = (sb.table(SUPABASE_TABLE).select(",".join(FEEDBACK_COLUMNS))
                       .order("id").range(start, start + SUPABASE_PAGE - 1).execute())
                batch = res.data or []
                rows.extend(batch)
                if len(batch) < SUPABASE_PAGE:
                    break
                start += SUPABASE_PAGE
            fb = pd.DataFrame(rows, columns=FEEDBACK_COLUMNS)
        except Exception as e:
            print(f"[supabase] load failed, using local CSV: {e}")
            fb = None
    if fb is None:
        fb = _load_local_feedback()
    fb = fb.dropna(subset=["content_id", "label"]).copy()
    fb["content_id"] = fb["content_id"].astype(str)
    fb["label"] = pd.to_numeric(fb["label"], errors="coerce")
    return fb.dropna(subset=["label"])


def user_matrix(answer_rows, options):
    """one-hot של תשובות המשתמש (20 עמודות)."""
    blocks = []
    for q in QUESTION_ORDER:
        opts = options[q]
        vals = [r.get(q, "") for r in answer_rows]
        blocks.append(np.array([[1.0 if v == o else 0.0 for o in opts] for v in vals], dtype=np.float32))
    return np.hstack(blocks)


# ------------------------------------------------------------
# מודל
# ------------------------------------------------------------
def build_training(bundle):
    opts = bundle["answer_options"]
    syn = bundle["synthetic"]
    X_items = bundle["X_items"]
    rows = syn[QUESTION_ORDER].to_dict("records")
    X = np.hstack([user_matrix(rows, opts), X_items[syn["item_idx"].values]])
    y = syn["label"].values.astype(int)
    # משקל לכל שורה: תשובות אמיתיות מהשאלון הקודם שוקלות יותר משורות שנבנו מכללים
    w = syn["weight"].values.astype(float) if "weight" in syn.columns else np.ones(len(y))

    fb = load_feedback()
    n_fb = 0
    if len(fb):
        fb = fb[fb["content_id"].astype(str).isin(bundle["id_to_idx"])]
        fb = fb[fb["discovery"].notna()] if "discovery" in fb else fb.iloc[0:0]
        if len(fb):
            idx = fb["content_id"].astype(str).map(bundle["id_to_idx"]).values
            Xf = np.hstack([user_matrix(fb[QUESTION_ORDER].fillna("").to_dict("records"), opts), X_items[idx]])
            X = np.vstack([X, Xf])
            y = np.concatenate([y, fb["label"].astype(int).values])
            w = np.concatenate([w, np.full(len(fb), FEEDBACK_WEIGHT)])
            n_fb = len(fb)
    return X, y, w, n_fb


def _train_model(bundle, sig):
    X, y, w, n_fb = build_training(bundle)
    X_tr, X_val, y_tr, y_val, w_tr, _ = train_test_split(X, y, w, test_size=0.15, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=220, max_depth=18, min_samples_leaf=4, max_features="sqrt",
                                 class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    clf.fit(X_tr, y_tr, sample_weight=w_tr)
    try:
        auc = roc_auc_score(y_val, clf.predict_proba(X_val)[:, list(clf.classes_).index(1)])
    except Exception:
        auc = float("nan")
    data = {"model": clf, "sig": sig, "auc": auc, "n_train": len(y), "n_feedback": n_fb}
    try:
        joblib.dump(data, MODEL_FILE, compress=1)
    except Exception as e:
        print(f"[model] save failed: {e}")
    return data


@st.cache_resource(show_spinner=False)
def _model_store():
    """מודלים שכבר אומנו, משותפים לכל המשתמשים בשרת."""
    return {"models": {}, "latest": None, "training": set(), "lock": threading.Lock()}


def _keep_only(store, data):
    """שומרים בזיכרון רק את המודל האחרון. כל מודל תופס כ-70MB, ולכן מודלים ישנים נמחקים מיד,
    אחרת הזיכרון של השרת מתמלא אחרי כמה משובים והאפליקציה קורסת."""
    store["models"] = {data["sig"]: data}
    store["latest"] = data
    gc.collect()
    try:                                   # בלינוקס: מחזירים למערכת זיכרון ששוחרר (אחרת הוא נשאר תפוס)
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def get_model(bundle_created, fb_sig, bundle):
    """מחזיר מודל מיד. אם נוסף פידבק חדש, המודל המעודכן מתאמן ברקע, ובינתיים משתמשים במודל האחרון.
    כך "התחל מחדש" לא מחכה לאימון. רק בהפעלה הראשונה של השרת (כשאין שום מודל) מחכים לאימון."""
    sig = f"{bundle_created}|{fb_sig}"
    store = _model_store()
    with store["lock"]:
        if sig in store["models"]:
            return store["models"][sig]
        latest = store["latest"]
        if latest is not None and not str(latest.get("sig", "")).startswith(f"{bundle_created}|"):
            latest = None          # המודל האחרון שייך לקטלוג קודם: לא משתמשים בו

    if latest is None and os.path.exists(MODEL_FILE):       # מודל שמור מהפעלה קודמת של השרת
        try:
            saved = joblib.load(MODEL_FILE)
            if str(saved.get("sig", "")).startswith(f"{bundle_created}|"):
                with store["lock"]:
                    _keep_only(store, saved)
                    latest = saved
                if saved["sig"] == sig:
                    return saved
        except Exception:
            pass

    if latest is None:                                        # אין שום מודל: מאמנים עכשיו (פעם אחת)
        data = _train_model(bundle, sig)
        with store["lock"]:
            _keep_only(store, data)
        return data

    with store["lock"]:
        start = not store["training"]          # אימון אחד בכל פעם. משוב שמגיע בזמן אימון ייכלל באימון הבא
        if start:
            store["training"].add(sig)
    if start:
        def _bg():
            try:
                data = _train_model(bundle, sig)
                with store["lock"]:
                    _keep_only(store, data)
            except Exception as e:
                print(f"[model] background training failed: {e}")
            finally:
                with store["lock"]:
                    store["training"].discard(sig)
        threading.Thread(target=_bg, daemon=True).start()
    return latest


def save_feedback(answers, cid, title, label):
    now_il = datetime.now(pytz.timezone("Asia/Jerusalem"))
    row = {"timestamp": now_il.strftime("%Y-%m-%d %H:%M:%S"), "content_id": cid, "title": title, "label": int(label)}
    row.update({q: answers.get(q, "") for q in QUESTION_ORDER})

    # 1) Supabase (אחסון קבוע). נשלח ברקע, כדי שהלחיצה על "מתאים לי" תגיב מיד ולא תחכה לרשת
    sb = get_supabase()
    if sb is not None:
        def _insert():
            try:
                sb.table(SUPABASE_TABLE).insert(row).execute()
            except Exception as e:
                print(f"[supabase] insert failed, saved locally only: {e}")
            finally:
                feedback_signature.clear()
        threading.Thread(target=_insert, daemon=True).start()

    # 2) גיבוי מקומי. תקלה כאן (למשל דיסק לקריאה בלבד) לא מפילה את האפליקציה
    try:
        df = pd.DataFrame([row], columns=FEEDBACK_COLUMNS)
        exists = os.path.exists(FEEDBACK_FILE)
        df.to_csv(FEEDBACK_FILE, mode="a" if exists else "w", header=not exists, index=False,
                  encoding="utf-8" if exists else "utf-8-sig")
    except Exception as e:
        print(f"[feedback] local CSV write failed: {e}")

    # 3) הפידבק החדש ייקלט בטעינה הבאה ובאימון הבא
    load_feedback.clear()
    feedback_signature.clear()


# ------------------------------------------------------------
# המלצות
# ------------------------------------------------------------
def _weighted_order(items, rng):
    """מסדר את הרשימה באקראי, כשלכותר גבוה יותר בדירוג יש סיכוי גבוה יותר להיות מוקדם.
    משקל לפי מיקום: הראשון 1, העשירי כחצי, השלושים כרבע."""
    if not items:
        return []
    w = 1.0 / (1.0 + np.arange(len(items)) / 10.0)
    keys = rng.random(len(items)) ** (1.0 / w)
    return [items[k] for k in np.argsort(-keys)]


def pick_diverse_batch(candidates, cat, answers, size=4, rng=None):
    """בוחר 4 כותרים מתוך הרשימה המדורגת (שכבר עברה את סינון הגיל, הזמן והביקורות):
    - 3 כרטיסים מוגרלים מתוך 30 המתאימים ביותר (ניצול: המלצות שהמודל בטוח בהן).
    - כרטיס אחד מוגרל מתוך המקומות 31 עד 150 (חקירה: הזדמנות לכותרים שעוד לא הוצגו ולא קיבלו משוב).
      למי שבחר "להיט", כרטיס החקירה נבחר רק מכותרים מוכרים (לפחות 1,000 מדרגים).
    כך משתמשים עם אותן תשובות לא מקבלים תמיד את אותם 4 כותרים, ויותר כותרים מקבלים משוב.
    כללי הגיוון נשמרים: לכל היותר כותר מונפש אחד (חוץ מצפייה עם ילדים או משפחה),
    לכל היותר אנימה יפנית אחת, ולכל היותר 2 מאותו ז'אנר ראשי.
    אם אין מספיק כותרים שעומדים בזה, משלימים מהרשימה הרגילה."""
    rng = rng if rng is not None else np.random.default_rng()
    max_anim = size if answers.get("watching_with") in ("ילדים", "משפחה") else 1
    batch, state = [], {"anim": 0, "anime": 0, "genre": {}}

    def try_add(r):
        c = cat.iloc[r["idx"]]
        is_anim = "אנימציה" in (c.get("genre_list") or [])
        is_anime = is_anim and c.get("original_language") == "ja"     # אנימה יפנית: לכל היותר אחת בסבב, לכל הקהלים
        g = c.get("genre", "")
        if r in batch or (is_anim and state["anim"] >= max_anim) or (is_anime and state["anime"] >= 1) \
                or state["genre"].get(g, 0) >= 2:
            return False
        batch.append(r)
        state["anim"] += is_anim
        state["anime"] += is_anime
        state["genre"][g] = state["genre"].get(g, 0) + 1
        return True

    exploit = _weighted_order(candidates[:EXPLOIT_POOL], rng)
    explore = list(candidates[EXPLOIT_POOL:EXPLORE_POOL])
    if answers.get("discovery") == HIT:        # מי שביקש להיט: גם כרטיס החקירה הוא כותר מוכר
        explore = [r for r in explore if cat.iloc[r["idx"]].get("vote_count", 0) >= KNOWN_VOTES]
    rng.shuffle(explore)
    n_exploit = size - 1 if explore else size
    for r in exploit:                          # 3 כרטיסי ניצול
        if len(batch) >= n_exploit:
            break
        try_add(r)
    for r in explore:                          # כרטיס חקירה אחד
        if len(batch) >= size:
            break
        try_add(r)
    for r in exploit + explore + list(candidates[EXPLORE_POOL:]):   # השלמה לפי כללי הגיוון
        if len(batch) >= size:
            break
        try_add(r)
    for r in candidates:                       # השלמה אחרונה, אם הגיוון השאיר פחות מ-4
        if len(batch) >= size:
            break
        if r not in batch:
            batch.append(r)
    return sorted(batch, key=lambda r: -r["score"])


def get_recommendations(answers, bundle, model_data):
    cat = bundle["catalog"]
    opts = bundle["answer_options"]
    n = len(cat)
    clf = model_data["model"]

    X = np.hstack([np.repeat(user_matrix([answers], opts), n, axis=0), bundle["X_items"]])
    proba = clf.predict_proba(X)[:, list(clf.classes_).index(1)]

    rating_norm = np.clip((cat["rating_filled"].values - 5) / 4, 0, 1)
    strict = answers.get("review_importance") == REVIEWS_STRICT
    score = 0.60 * proba + 0.40 * rating_norm if strict else 0.90 * proba + 0.10 * rating_norm
    # השאלה החמישית: "להיט" מקדם כותרים מוכרים, "פנינה נסתרת" מקדמת כותרים פחות מוכרים.
    # "מוכר" נמדד לפי מספר המדרגים (בסולם לוגריתמי, 0 עד 1). אין קידום כללי לכותרים מוכרים.
    votes_log = np.log1p(cat["vote_count"].values.astype(float))
    known = (votes_log - votes_log.min()) / max(votes_log.max() - votes_log.min(), 1e-9)
    if answers.get("discovery") == HIT:
        score = score + DISCOVERY_WEIGHT * known
    elif answers.get("discovery") == GEM:
        score = score + DISCOVERY_WEIGHT * (1 - known)
    # עדיפות קלה לתוכן באנגלית או בעברית, השפות שרוב הצופים בישראל רגילים אליהן.
    # זו תוספת קטנה לציון ולא סינון: תוכן בשפות אחרות עדיין מופיע כשהוא מתאים מאוד.
    lang = cat["original_language"].values
    score = score + LANG_BONUS * np.isin(lang, ["en", "he"])
    if answers.get("discovery") == SURPRISE:
        score = score + np.random.default_rng(int(time.time())).normal(0, 0.06, n)

    # מסנני גיל (לא מרפים אותם אף פעם)
    age = cat["age_group"].values
    group = answers.get("watching_with")
    if group == "ילדים":
        age_ok = age == AGE_FAMILY
    elif group == "משפחה":
        age_ok = np.isin(age, [AGE_FAMILY, AGE_TEEN])
    else:
        age_ok = np.ones(n, dtype=bool)

    # זמן: פרק/סרט שנכנס בזמן הפנוי. "מעל שעתיים" = הכול נכנס
    lo, hi = bundle["time_slots"].get(answers.get("time_available"), (0, 9999))
    rt = cat["runtime_min"].values
    time_ok = rt <= hi * 1.1

    review_ok = (cat["has_rating"].values & (cat["rating"].values >= MIN_RATING_STRICT)
                 & (cat["vote_count"].values >= MIN_VOTES_STRICT)) if strict else np.ones(n, dtype=bool)

    order = np.argsort(-score)
    stages = [(age_ok & time_ok & review_ok, None),
              (age_ok & review_ok, "time"),
              (age_ok, "filters")]
    results, used, note = [], set(), None
    for mask, relax in stages:
        if relax and len(results) >= 4:
            break
        added = [i for i in order if mask[i] and i not in used][:400]
        if relax and added:
            note = relax
        for i in added:
            used.add(i)
            results.append({"id": cat.at[i, "id"], "idx": int(i), "score": float(score[i])})

    note_txt = None
    if note == "filters":
        note_txt = "לא מצאנו תכנים שעונים על כל הדרישות שלך — הנה התכנים הקרובים ביותר."
    elif note == "time":
        note_txt = f"לא מצאנו מספיק תכנים בטווח של '{answers.get('time_available')}' — הנה התכנים הקרובים ביותר."
    return results, note_txt


# ------------------------------------------------------------
# כרטיסייה
# ------------------------------------------------------------
def stars(r):
    try:
        f = max(0, min(5, round(float(r) / 2)))
        return "★" * f + "☆" * (5 - f)
    except Exception:
        return "☆☆☆☆☆"


def card_html(c):
    e = lambda s: html.escape(str(s or ""), quote=True)
    poster = str(c.get("poster_url") or "").strip()
    if not poster or poster in ("nan", "None"):
        poster = PLACEHOLDER
    title = e(c.get("title"))
    year = int(c["year"]) if c.get("year") else "—"
    meta = [str(year), f"{int(c['runtime_min'])} דק'" + (" לפרק" if c["content_type"] == "סדרה" else "")]
    if c["content_type"] == "סדרה":
        if c.get("seasons"):
            meta.append(f"{int(c['seasons'])} עונות" if int(c["seasons"]) > 1 else "עונה אחת")
        if c.get("episodes"):
            meta.append(f"{int(c['episodes'])} פרקים")
    meta_str = " · ".join([e(c["content_type"])] + meta)

    age = c.get("age_group") or AGE_NR
    chips = "".join(f'<span class="genre-chip">{e(g)}</span>' for g in list(c.get("genre_list") or [])[:4])
    if c.get("has_rating"):
        rat = f'{stars(c["rating"])} <span style="color:rgba(255,255,255,0.55);font-size:0.78rem">{float(c["rating"]):.1f} ({int(c["vote_count"]):,} מדרגים)</span>'
    else:
        rat = '<span style="color:rgba(255,255,255,0.5);font-size:0.78rem">עדיין אין דירוג קהל</span>'
    watch = e(c.get("watch_url") or "https://www.netflix.com/")
    trailer = e(c.get("trailer_url") or "")
    cid_attr = e(c.get("id"))
    title_attr = e(str(c.get("title") or "")[:100])
    ga = lambda ev: (f'data-ga-event="{ev}" data-content-id="{cid_attr}" data-title="{title_attr}" '
                     f'onclick="if(window.smmTrackLink){{window.smmTrackLink(this, event);}}"')
    return (f'<div class="movie-card">'
            f'<img class="movie-poster" src="{e(poster)}" alt="{title}" onerror="this.onerror=null;this.src=\'{PLACEHOLDER}\'"/>'
            f'<div class="movie-title">{title}</div>'
            f'<div class="movie-meta">{meta_str}</div>'
            f'<div class="badge-row"><span class="age-badge {AGE_CLASS.get(age, "age-nr")}">{e(age)}</span>{chips}</div>'
            f'<div class="movie-stars">{rat}</div>'
            f'<div class="movie-overview">{e(c.get("overview"))}</div>'
            f'<div class="card-actions">'
            f'<a class="btn-watch" href="{watch}" target="_blank" rel="noopener noreferrer" {ga("click_watch_netflix")}>▶️ לצפייה בנטפליקס</a>'
            f'<a class="btn-trailer" href="{trailer}" target="_blank" rel="noopener noreferrer" {ga("click_watch_trailer")}>🎬 טריילר ביוטיוב</a>'
            f'</div></div>')


# ------------------------------------------------------------
# מסכים
# ------------------------------------------------------------
def reset_session():
    for k in SESSION_KEYS:
        st.session_state.pop(k, None)


def screen_welcome():
    st.markdown(logo_html(560), unsafe_allow_html=True)
    h = datetime.now(pytz.timezone("Asia/Jerusalem")).hour
    g = ("בוקר טוב" if 5 <= h < 12 else "צהריים טובים" if h < 17 else "ערב טוב" if h < 21 else "לילה טוב")
    st.markdown(f'<div class="center" style="margin-bottom:0.3rem"><span style="font-size:2.2rem;font-weight:900">{g}!</span></div>'
                f'<div class="center" style="margin-bottom:1.8rem"><span style="font-size:1.25rem;color:rgba(255,255,255,0.82);line-height:1.6">'
                f'ברוכים הבאים ל‑Stream My Mood<br>בואו נמצא לכם מה לראות בנטפליקס.</span></div>', unsafe_allow_html=True)
    _, c2, _ = st.columns([1, 2, 1])
    with c2:
        if st.button("לחצו כאן כדי להתחיל!"):
            st.session_state.update({"screen": "quiz", "q_index": 0, "answers": {}, "seen_ids": set(),
                                     "ranked": None, "liked": set(), "current_batch": None, "note": None,
                                     "model_sig": feedback_signature(), "batch_number": 0})
            track_event("quiz_started", {"screen": "welcome"})
            st.rerun()


def screen_quiz(bundle):
    st.markdown(logo_html(420), unsafe_allow_html=True)
    q_idx = st.session_state.q_index
    qid = QUESTION_ORDER[q_idx]
    options = bundle["answer_options"][qid]
    total = len(QUESTION_ORDER)
    pct = int((q_idx / total) * 100)
    st.markdown(f'<div class="prog-outer"><div class="prog-wrap"><div class="prog-fill" style="width:{pct}%"></div></div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="center" style="font-size:0.85rem;color:rgba(255,255,255,0.5);margin-bottom:0.8rem">שאלה {q_idx + 1} מתוך {total}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="center" style="font-size:1.8rem;font-weight:800;margin-bottom:1.4rem">{QUESTION_TEXTS[qid]}</div>', unsafe_allow_html=True)
    cur = st.session_state.answers.get(qid)
    idx = options.index(cur) if cur in options else 0
    sel = st.radio("בחרו תשובה", options, index=idx, key=f"r_{q_idx}", label_visibility="hidden")
    st.session_state.answers[qid] = sel
    st.markdown("<br>", unsafe_allow_html=True)
    _, c2, _ = st.columns([1, 2, 1])
    with c2:
        if st.button("לשאלה הבאה" if q_idx < total - 1 else "קבלו המלצות!"):
            track_event("question_answered", {"question_id": qid, "question_number": q_idx + 1, "answer_value": sel})
            if q_idx == total - 1:
                track_event("quiz_completed", {q: st.session_state.answers.get(q, "") for q in QUESTION_ORDER})
            if q_idx < total - 1:
                st.session_state.q_index += 1
            else:
                st.session_state.screen = "loading"
            st.rerun()


def screen_loading(bundle, model_data):
    """מסך טעינה כשכבה שמכסה את כל החלון. כך שום דבר מהמסך הקודם (השאלה והתשובות) לא נראה מתחתיה."""
    t0 = time.time()
    st.markdown(f'''
<div class="smm-overlay">
  {logo_html(360)}
  <div class="clap-wrap"><span class="clap">🎬</span></div>
  <div class="center clap-dots" style="margin-top:0.8rem"><span></span><span></span><span></span></div>
  <div class="overlay-texts">
    <div class="loading-txt t1">מכינים המלצה שתתאים לך בול…</div>
    <div class="loading-txt t2">בודקים את מצב הרוח שלך…</div>
    <div class="loading-txt t3">סורקים את הקטלוג של נטפליקס…</div>
  </div>
</div>''', unsafe_allow_html=True)
    if not st.session_state.get("ranked"):
        ranked, note = get_recommendations(st.session_state.answers, bundle, model_data)
        st.session_state.ranked, st.session_state.note = ranked, note
    time.sleep(max(0.0, INTRO_SECONDS - (time.time() - t0)))
    st.session_state.screen = "results"
    st.rerun()


def screen_results(bundle, model_data):
    st.markdown(logo_html(380), unsafe_allow_html=True)
    cat = bundle["catalog"]
    answers = st.session_state.answers
    seen_ids = st.session_state.get("seen_ids", set())
    if not st.session_state.get("ranked"):
        st.session_state.ranked, st.session_state.note = get_recommendations(answers, bundle, model_data)
    ranked = st.session_state.ranked

    if st.session_state.get("current_batch") is None:
        batch = pick_diverse_batch([r for r in ranked if r["id"] not in seen_ids], cat, answers)
        st.session_state.current_batch = batch
        if batch:
            st.session_state.batch_number = st.session_state.get("batch_number", 0) + 1
        seen_ids.update(r["id"] for r in batch)
        st.session_state.seen_ids = seen_ids
    batch = st.session_state.current_batch

    if not batch:
        st.markdown('<div class="center big" style="margin:2rem 0">לא קיימות המלצות נוספות בהתאם להגדרות שלך.</div>', unsafe_allow_html=True)
        _, c2, _ = st.columns([1, 2, 1])
        with c2:
            if st.button("התחל מחדש"):
                track_event("session_restarted", {"screen": "results", "batch_number": st.session_state.get("batch_number", 0)})
                reset_session()
                st.rerun()
        return

    st.markdown('<div class="center" style="font-size:1.35rem;font-weight:800;margin-bottom:0.6rem">ההמלצות שלנו עבורך</div>', unsafe_allow_html=True)
    if st.session_state.get("note"):
        st.markdown(f'<div class="note">{html.escape(st.session_state.note)}</div>', unsafe_allow_html=True)

    cols = st.columns(4)
    for pos, (col, r) in enumerate(zip(cols, batch), start=1):
        c = cat.iloc[r["idx"]]
        cid = r["id"]
        with col:
            st.markdown(card_html(c), unsafe_allow_html=True)
            if cid in st.session_state.liked:
                st.markdown(f'<div style="text-align:center;color:{RED};font-size:1rem;margin-top:0.9rem;font-weight:700;height:2.6rem">❤️ נוסף לאימון!</div>', unsafe_allow_html=True)
            else:
                if st.button("👍 מתאים לי", key=f"like_{cid}"):
                    save_feedback(answers, cid, c["title"], 1)
                    track_event("recommendation_liked", {"content_id": cid, "title": c["title"], "position": pos})
                    st.session_state.liked.add(cid)
                    st.rerun()

    st.markdown("<br><br>", unsafe_allow_html=True)
    next_avail = [r for r in ranked if r["id"] not in seen_ids]
    _, c2, _ = st.columns([1, 2, 1])
    with c2:
        if next_avail:
            if st.button("לא אהבתי את ההמלצות האלה, אשמח להמלצות נוספות"):
                # כותרים שהוצגו ולא קיבלו לייק נשמרים כדוגמה שלילית לאימון
                for r in batch:
                    if r["id"] not in st.session_state.liked:
                        save_feedback(answers, r["id"], cat.iloc[r["idx"]]["title"], 0)
                track_event("recommendations_rejected", {"batch_number": st.session_state.get("batch_number", 1)})
                st.session_state.current_batch = None
                st.rerun()
        else:
            st.markdown('<div class="center sub">לא קיימות המלצות נוספות בהתאם להגדרות שלך.</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("התחל מחדש"):
            track_event("session_restarted", {"screen": "results", "batch_number": st.session_state.get("batch_number", 0)})
            reset_session()
            st.rerun()


# ------------------------------------------------------------
def main():
    if not os.path.exists(PREPARED_FILE):
        with st.container():
            st.markdown(logo_html(420), unsafe_allow_html=True)
            st.markdown('<div class="center big">חסר הקובץ catalog_prepared.pkl</div>'
                        '<div class="center sub">יש להריץ קודם בטרמינל: <b>py prepare_catalog.py</b></div>', unsafe_allow_html=True)
        return
    migrate_feedback_file()
    bundle = load_bundle(os.path.getmtime(PREPARED_FILE))

    if "liked" not in st.session_state:
        st.session_state.liked = set()
    if "screen" not in st.session_state:
        st.session_state.screen = "welcome"
    # המודל מתאמן מחדש בתחילת כל סבב (אחרי "התחל מחדש") אם נוסף פידבק חדש
    sig = st.session_state.get("model_sig") or feedback_signature()

    s = st.session_state.screen
    # המסך נבנה תמיד באותו מכל ובאותו מקום בדף, כך שבריצה חוזרת (למשל אחרי "מתאים לי") הוא מתעדכן
    # במקום ולא קופץ. מסך הטעינה מטפל בעצמו ברכיבים שנשארו מהשאלון (ראו screen_loading).
    with st.container():
        with st.spinner("מכין את המערכת..."):
            model_data = get_model(bundle["created"], sig, bundle)
        if s == "welcome":
            screen_welcome()
        elif s == "quiz":
            screen_quiz(bundle)
        elif s == "loading":
            screen_loading(bundle, model_data)
        elif s == "results":
            screen_results(bundle, model_data)

    # Google Analytics בסוף הדף: רכיב בגובה 0 שלא מזיז את שאר הרכיבים
    render_analytics()


if __name__ == "__main__":
    main()
