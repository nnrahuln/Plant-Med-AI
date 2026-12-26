import difflib
import hashlib
import json
import os
import pickle
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.preprocessing import image as keras_image

# ---------------------------------------------------------------------------
# Paths & Page Config — Strictly Light Botanical Bento Studio (No Sidebar)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASS_FILE = os.path.join(BASE_DIR, "class_indices.pkl")
WEIGHTS_FILE = os.path.join(BASE_DIR, "model_weights.weights.h5")
EXCEL_FILE = os.path.join(BASE_DIR, "sci -123.xlsx")
DB_FILE = os.path.join(BASE_DIR, "plantmed.db")

st.set_page_config(
    page_title="PLANTMED Studio — Light Botanical AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Reference Maps (Aliases, Karnataka GPS Presets, Toxic Species Advisories)
# ---------------------------------------------------------------------------
KARNATAKA_DISTRICTS = {
    "Custom Coordinates": (12.971600, 77.594600),
    "Bengaluru": (12.971600, 77.594600),
    "Mysuru": (12.295800, 76.639400),
    "Kodagu (Coorg)": (12.337500, 75.806900),
    "Chikkamagaluru": (13.316100, 75.772000),
    "Shivamogga": (13.929900, 75.568100),
    "Udupi": (13.340900, 74.742100),
    "Dakshina Kannada (Mangaluru)": (12.914100, 74.856000),
    "Uttara Kannada (Karwar)": (14.813600, 74.129700),
    "Hassan": (13.003300, 76.100400),
    "Tumakuru": (13.337900, 77.117300),
    "Belagavi": (15.849700, 74.497700),
    "Dharwad": (15.458900, 75.007800),
    "Ballari": (15.139400, 76.921400),
}

COMMON_ALIASES = {
    "tulsi": "Ocimum sanctum",
    "tulasi": "Ocimum sanctum",
    "holy basil": "Ocimum sanctum",
    "neem": "Azadirachta indica",
    "bevu": "Azadirachta indica",
    "aloe": "Aloe vera",
    "aloe vera": "Aloe vera",
    "ashwagandha": "Withania somnifera (Cultivation)",
    "amla": "Phyllanthus embilica",
    "gooseberry": "Phyllanthus embilica",
    "brahmi": "Bacopa monnieri",
    "gotu kola": "Centella asiatica",
    "hibiscus": "Hibiscus - rosa sinensis",
    "dasavala": "Hibiscus - rosa sinensis",
    "black pepper": "Piper nigrum",
    "pepper": "Piper nigrum",
    "cardamom": "Elettaria cardamomum",
    "mango": "Mangifera indica",
    "henna": "Lawsonia inermis",
    "mehendi": "Lawsonia inermis",
    "banyan": "Ficus benghalensis",
    "stevia": "Stevia rebaudiana",
    "turmeric": "Curcuma aromatica",
    "nutmeg": "Myristica fragrans",
    "vetiver": "Vetiveria zizanioides",
    "bael": "Aegle marmelos",
    "bilva": "Aegle marmelos",
    "shatavari": "Asparagus racemosus",
    "bhringraj": "Eclipta alba",
    "vasaka": "Justicia Adhatoda",
    "adhatoda": "Justicia Adhatoda",
    "datura": "Datura metal",
    "jamun": "Eugenia jambolana",
    "kokum": "Garcinia indica",
    "senna": "Cassia angustifolia",
    "punarnava": "Boerhaavia diffusa",
    "kalmegh": "Andrographis paniculata",
    "gurmar": "Gymnema sylvestre",
    "velvet bean": "Mucuna pruriens",
    "custard apple": "Anona squamosa",
    "rosary pea": "Abrus precatorius",
    "gulaganji": "Abrus precatorius",
    "wood apple": "Feronia limonia",
    "chicory": "Cichorum intybus",
    "indigo": "Indigofera tinctoria",
}

TOXIC_ADVISORIES = {
    "Abrus precatorius": (
        "HIGH TOXICITY CAUTION: Seeds contain abrin, a potent toxin. Never ingest based on AI output.",
        "ಅತ್ಯಂತ ಎಚ್ಚರಿಕೆ: ಗುಲಗಂಜಿ ಬೀಜಗಳಲ್ಲಿ ವಿಷಕಾರಿ ಅಂಶವಿದೆ. AI ಫಲಿತಾಂಶದ ಆಧಾರದ ಮೇಲೆ ಎಂದಿಗೂ ಸೇವಿಸಬೇಡಿ.",
    ),
    "Datura metal": (
        "HIGH TOXICITY CAUTION: Contains potent tropane alkaloids that can cause severe poisoning.",
        "ಅತ್ಯಂತ ಎಚ್ಚರಿಕೆ: ಉಮ್ಮತ್ತಿ ಸಸ್ಯದಲ್ಲಿ ತೀವ್ರ ವಿಷಕಾರಿ ಅಂಶಗಳಿವೆ. ಸ್ವಯಂ ಬಳಕೆ ಅಪಾಯಕಾರಿ.",
    ),
    "Gloriosa superba": (
        "HIGH TOXICITY CAUTION: Tubers and seeds contain colchicine, which can be fatal if ingested.",
        "ಅತ್ಯಂತ ಎಚ್ಚರಿಕೆ: ಗೌರಿ ಹೂವಿನ ಗೆಡ್ಡೆ ಮತ್ತು ಬೀಜಗಳಲ್ಲಿ ವಿಷಕಾರಿ ಕೋಲ್ಚಿಸಿನ್ ಅಂಶವಿದೆ.",
    ),
    "Calotropis procera": (
        "CAUTION: Milky latex is toxic and can irritate skin/eyes or cause cardiac toxicity if ingested.",
        "ಎಚ್ಚರಿಕೆ: ಎಕ್ಕದ ಗಿಡದ ಹಾಲು ವಿಷಕಾರಿಯಾಗಿದ್ದು ಚರ್ಮ ಮತ್ತು ಕಣ್ಣಿಗೆ ಹಾನಿಕಾರಕವಾಗಿದೆ.",
    ),
    "Caltropis gigantia": (
        "CAUTION: Milky latex is toxic and can irritate skin/eyes or cause severe poisoning if ingested.",
        "ಎಚ್ಚರಿಕೆ: ಎಕ್ಕದ ಗಿಡದ ಹಾಲು ವಿಷಕಾರಿಯಾಗಿದ್ದು ತಜ್ಞರ ಮಾರ್ಗದರ್ಶನವಿಲ್ಲದೆ ಬಳಸಬಾರದು.",
    ),
    "Argemone mexicana": (
        "HIGH TOXICITY CAUTION: Seeds and oil contain toxic alkaloids (sanguinarine).",
        "ಅತ್ಯಂತ ಎಚ್ಚರಿಕೆ: ಈ ಸಸ್ಯದ ಬೀಜ ಮತ್ತು ಎಣ್ಣೆಯಲ್ಲಿ ವಿಷಕಾರಿ ಅಂಶಗಳಿವೆ.",
    ),
    "Aristolochia indica": (
        "HIGH TOXICITY CAUTION: Contains aristolochic acids associated with severe kidney toxicity.",
        "ಅತ್ಯಂತ ಎಚ್ಚರಿಕೆ: ಇದರಲ್ಲಿ ಮೂತ್ರಪಿಂಡಕ್ಕೆ ಹಾನಿಕಾರಕವಾದ ಅಂಶಗಳಿವೆ. ಸ್ವಯಂ ಸೇವನೆ ಮಾಡಬೇಡಿ.",
    ),
    "Aristolochia bractealata": (
        "HIGH TOXICITY CAUTION: Contains aristolochic acids associated with severe kidney toxicity.",
        "ಅತ್ಯಂತ ಎಚ್ಚರಿಕೆ: ಇದರಲ್ಲಿ ಮೂತ್ರಪಿಂಡಕ್ಕೆ ಹಾನಿಕಾರಕವಾದ ಅಂಶಗಳಿವೆ. ಸ್ವಯಂ ಸೇವನೆ ಮಾಡಬೇಡಿ.",
    ),
    "Aristolochia tagala": (
        "HIGH TOXICITY CAUTION: Contains aristolochic acids associated with severe kidney toxicity.",
        "ಅತ್ಯಂತ ಎಚ್ಚರಿಕೆ: ಇದರಲ್ಲಿ ಮೂತ್ರಪಿಂಡಕ್ಕೆ ಹಾನಿಕಾರಕವಾದ ಅಂಶಗಳಿವೆ. ಸ್ವಯಂ ಸೇವನೆ ಮಾಡಬೇಡಿ.",
    ),
    "Citrullus colocynthis": (
        "CAUTION: Strongly purgative and toxic in small doses; never self-administer.",
        "ಎಚ್ಚರಿಕೆ: ಸಣ್ಣ ಪ್ರಮಾಣದಲ್ಲೂ ತೀವ್ರ ಪರಿಣಾಮ ಬೀರುವುದರಿಂದ ವೈದ್ಯರ ಸಲಹೆಯಿಲ್ಲದೆ ಬಳಸಬೇಡಿ.",
    ),
    "Catharanthus rosea": (
        "CAUTION: Contains potent vinca alkaloids; unsafe for unsupervised internal consumption.",
        "ಎಚ್ಚರಿಕೆ: ನಿತ್ಯಪುಷ್ಪದಲ್ಲಿ ಪ್ರಬಲ ಅಂಶಗಳಿವೆ; ವೈದ್ಯರ ಸಲಹೆಯಿಲ್ಲದೆ ಸೇವಿಸಬಾರದು.",
    ),
    "Alstonia scholaris": (
        "CAUTION: Contains bioactive alkaloids; verify species and consult a qualified practitioner.",
        "ಎಚ್ಚರಿಕೆ: ಬಳಸುವ ಮೊದಲು ಅರ್ಹ ವೈದ್ಯರು ಅಥವಾ ಸಸ್ಯಶಾಸ್ತ್ರಜ್ಞರ ಸಲಹೆ ಪಡೆಯಿರಿ.",
    ),
}


# ---------------------------------------------------------------------------
# Light Botanical Bento Studio CSS (Zero Left Sidebar, Crisp Light Theme)
# ---------------------------------------------------------------------------
def inject_light_studio_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Noto+Sans+Kannada:wght@400;600;700&display=swap');

        :root {
            --canvas: #F3F7F2;
            --surface: #FFFFFF;
            --surface-soft: #EAF3EA;
            --border: #D3E3D0;
            --ink: #0F2417;
            --muted: #4C6555;
            --emerald: #14532D;
            --emerald-bright: #16A34A;
            --emerald-soft: #DCFCE7;
            --amber: #B45309;
            --amber-soft: #FEF3C7;
            --crimson: #B91C1C;
            --crimson-soft: #FEE2E2;
        }

        /* Hide default Streamlit left sidebar & menu completely */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        section[data-testid="stSidebar"],
        #MainMenu,
        footer {
            display: none !important;
        }

        html, body, [data-testid="stAppViewContainer"], .main {
            background: radial-gradient(circle at 0% 0%, #E6F4E8 0%, #F3F7F2 45%, #FAFBF8 100%) !important;
            color: var(--ink) !important;
            font-family: 'Plus Jakarta Sans', 'Noto Sans Kannada', sans-serif !important;
        }

        header[data-testid="stHeader"] { background: transparent !important; }

        .block-container {
            padding-top: 1rem !important;
            padding-bottom: 3rem !important;
            max-width: 1280px !important;
        }

        /* Top Command Bar */
        .topbar {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 0.9rem 1.35rem;
            box-shadow: 0 8px 24px rgba(15, 36, 23, 0.06);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 0.7rem;
        }
        .brand { display: flex; align-items: center; gap: 0.85rem; }
        .brand-logo {
            width: 46px; height: 46px; border-radius: 14px;
            background: linear-gradient(135deg, #14532D 0%, #22C55E 100%);
            color: #FFFFFF; display: flex; align-items: center; justify-content: center;
            font-size: 1.45rem; box-shadow: 0 6px 14px rgba(20, 83, 45, 0.25);
        }
        .brand-title { font-size: 1.28rem; font-weight: 800; color: var(--ink); letter-spacing: -0.025em; line-height: 1.1; }
        .brand-sub { font-size: 0.8rem; color: var(--muted); font-weight: 500; margin-top: 2px; }
        .live-pill {
            display: inline-flex; align-items: center; gap: 0.4rem;
            background: var(--emerald-soft); color: var(--emerald);
            border: 1px solid #86EFAC; border-radius: 999px;
            padding: 0.36rem 0.88rem; font-size: 0.76rem; font-weight: 700;
        }

        /* Top Horizontal Pill Navigation */
        div[role="radiogroup"] {
            background: #FFFFFF;
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 0.34rem 0.5rem;
            gap: 0.28rem !important;
            box-shadow: 0 4px 14px rgba(15, 36, 23, 0.04);
            flex-wrap: wrap;
        }
        div[role="radiogroup"] label {
            background: transparent !important;
            border-radius: 11px !important;
            padding: 0.42rem 0.92rem !important;
            margin: 0 !important;
            transition: all 0.15s ease;
        }
        div[role="radiogroup"] label:hover { background: var(--surface-soft) !important; }
        div[role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(135deg, #14532D, #15803D) !important;
            box-shadow: 0 4px 12px rgba(20, 83, 45, 0.22);
        }
        div[role="radiogroup"] label:has(input:checked) p { color: #FFFFFF !important; font-weight: 700 !important; }
        div[role="radiogroup"] input[type="radio"] { display: none !important; }

        /* Hero Bento */
        .hero-bento {
            background: linear-gradient(122deg, #FFFFFF 0%, #E9F9EE 58%, #FEF9E6 100%);
            border: 1px solid var(--border);
            border-radius: 24px;
            padding: 2rem 2.2rem;
            box-shadow: 0 10px 30px rgba(15, 36, 23, 0.06);
            margin: 0.6rem 0 1.15rem 0;
        }
        .hero-tag {
            display: inline-block; background: #FFFFFF; border: 1px solid #B7D8B2;
            color: var(--emerald); font-size: 0.72rem; font-weight: 800;
            letter-spacing: 0.08em; padding: 0.3rem 0.85rem; border-radius: 999px; margin-bottom: 0.8rem;
        }
        .hero-bento h1 { margin: 0 0 0.55rem 0; font-size: 2.1rem; font-weight: 800; color: var(--ink); letter-spacing: -0.03em; line-height: 1.18; }
        .hero-bento p { margin: 0; color: var(--muted); font-size: 0.98rem; line-height: 1.65; max-width: 820px; }

        /* Bento Cards & KPIs */
        .bento-card {
            background: #FFFFFF; border: 1px solid var(--border);
            border-radius: 20px; padding: 1.3rem 1.45rem;
            box-shadow: 0 6px 20px rgba(15, 36, 23, 0.045); margin-bottom: 0.95rem;
        }
        .bento-soft {
            background: var(--surface-soft); border: 1px solid var(--border);
            border-radius: 15px; padding: 0.95rem 1.1rem;
        }
        .kpi-card {
            background: #FFFFFF; border: 1px solid var(--border);
            border-top: 4px solid #16A34A; border-radius: 18px;
            padding: 1.1rem 1.25rem; box-shadow: 0 6px 18px rgba(15, 36, 23, 0.045);
        }
        .kpi-lbl { font-size: 0.74rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
        .kpi-num { font-size: 1.95rem; font-weight: 800; color: var(--emerald); margin-top: 0.25rem; line-height: 1.1; }
        .kpi-sub { font-size: 0.77rem; color: var(--muted); margin-top: 0.25rem; }

        /* Result Card */
        .result-banner {
            background: linear-gradient(135deg, #FFFFFF 0%, #ECFDF3 100%);
            border: 1px solid #B7DFC1; border-left: 6px solid #14532D;
            border-radius: 20px; padding: 1.35rem 1.5rem;
            box-shadow: 0 8px 24px rgba(15, 36, 23, 0.06); margin-bottom: 0.95rem;
        }
        .flbl { font-size: 0.72rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 0.25rem; }
        .fval { font-size: 0.98rem; color: var(--ink); line-height: 1.65; margin-bottom: 0.85rem; }
        .conf-track { width: 100%; height: 12px; background: #DCEAD9; border-radius: 999px; overflow: hidden; margin: 0.5rem 0 0.8rem 0; }
        .conf-fill { height: 100%; border-radius: 999px; }
        .badge-ok { background: var(--emerald-soft); color: var(--emerald); border: 1px solid #86EFAC; padding: 0.42rem 0.9rem; border-radius: 12px; font-weight: 700; font-size: 0.85rem; display: inline-block; }
        .badge-warn { background: var(--amber-soft); color: var(--amber); border: 1px solid #FCD34D; padding: 0.42rem 0.9rem; border-radius: 12px; font-weight: 700; font-size: 0.85rem; display: inline-block; }
        .badge-err { background: var(--crimson-soft); color: var(--crimson); border: 1px solid #FCA5A5; padding: 0.42rem 0.9rem; border-radius: 12px; font-weight: 700; font-size: 0.85rem; display: inline-block; }

        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #14532D, #15803D) !important;
            color: #FFFFFF !important; border: none !important;
            border-radius: 12px !important; font-weight: 700 !important;
            box-shadow: 0 4px 12px rgba(20, 83, 45, 0.22) !important;
        }
        .stButton > button[kind="secondary"] {
            background: #FFFFFF !important; color: #14532D !important;
            border: 1px solid #B7D8B2 !important; border-radius: 12px !important; font-weight: 700 !important;
        }
        .studio-footer {
            text-align: center; color: var(--muted); font-size: 0.8rem;
            margin-top: 2rem; padding-top: 1rem; border-top: 1px solid var(--border);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data, Model & SQLite Persistence
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_excel(EXCEL_FILE).fillna("")


@st.cache_data
def load_classes():
    with open(CLASS_FILE, "rb") as f:
        ci = pickle.load(f)
    return {int(v): k for k, v in ci.items()}


@st.cache_resource
def load_model():
    if not os.path.exists(WEIGHTS_FILE):
        raise FileNotFoundError(
            f"Missing '{WEIGHTS_FILE}'. Copy 'model_weights.weights.h5' into this folder."
        )
    idx_to_class = load_classes()
    base = keras.applications.InceptionV3(weights=None, include_top=False, input_shape=(224, 224, 3))
    model = keras.Sequential(
        [
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(len(idx_to_class), activation="softmax"),
        ]
    )
    model.build((None, 224, 224, 3))
    model.load_weights(WEIGHTS_FILE)
    return model


def db_init():
    with sqlite3.connect(DB_FILE) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                plant TEXT,
                confidence REAL,
                latitude REAL,
                longitude REAL,
                verified INTEGER DEFAULT 0,
                notes TEXT
            )"""
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS expert_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                observation_id INTEGER,
                plant TEXT,
                reviewer TEXT,
                status TEXT,
                comments TEXT
            )"""
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS validation_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                predicted_plant TEXT,
                confidence REAL,
                is_correct INTEGER,
                actual_plant TEXT,
                source_note TEXT
            )"""
        )
        con.execute(
            """CREATE TABLE IF NOT EXISTS farmer_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                farmer_name TEXT,
                district TEXT,
                plant TEXT,
                rating INTEGER,
                category TEXT,
                message TEXT
            )"""
        )
        cols = [r[1] for r in con.execute("PRAGMA table_info(expert_reviews)").fetchall()]
        if "observation_id" not in cols:
            con.execute("ALTER TABLE expert_reviews ADD COLUMN observation_id INTEGER")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def run_query(sql, params=()):
    with sqlite3.connect(DB_FILE) as con:
        con.execute(sql, params)


def read_table(table):
    with sqlite3.connect(DB_FILE) as con:
        return pd.read_sql_query(f"SELECT * FROM {table} ORDER BY id DESC", con)


def prepare_image(upload):
    img = Image.open(upload).convert("RGB")
    arr = keras_image.img_to_array(img.resize((224, 224)))
    return img, preprocess_input(np.expand_dims(arr, 0))


def plant_details(df, name):
    m = df[df["Scientific_name"].astype(str).str.strip().str.lower() == name.strip().lower()]
    return m.iloc[0].to_dict() if not m.empty else {}


def confidence_meta(conf):
    if conf >= 85:
        return "High Confidence Match", "ok", "#16A34A"
    if conf >= 60:
        return "Moderate Confidence — Cross-Check Recommended", "warn", "#D97706"
    return "Low Confidence — Verify with a Botanist Before Use", "err", "#DC2626"


def get_plant_info(d, info_lang):
    """Translate ONLY the plant's information fields when Kannada is selected."""
    kn_name = str(d.get("Kannada Name", "N/A")).strip() or "N/A"
    if info_lang == "Kannada":
        return {
            "lbl_local": "ಕನ್ನಡ ಹೆಸರು (Local Name)",
            "lbl_parts": "ಬಳಸುವ ಭಾಗಗಳು (Parts Used)",
            "lbl_area": "ಬೆಳೆಯುವ ಪ್ರದೇಶ (Grown Area)",
            "lbl_uses": "ಔಷಧೀಯ ಉಪಯೋಗಗಳು (Medicinal Uses)",
            "lbl_prep": "ತಯಾರಿಕಾ ವಿಧಾನ (Preparation — Kannada)",
            "local_name": kn_name,
            "parts": str(d.get("Parts_used_kn", "")).strip() or str(d.get("Parts_used", "ಲಭ್ಯವಿಲ್ಲ")),
            "area": str(d.get("Grown_Area_kn", "")).strip() or str(d.get("Grown_Area", "ಲಭ್ಯವಿಲ್ಲ")),
            "uses": str(d.get("Uses_kn", "")).strip() or str(d.get("Uses", "ಲಭ್ಯವಿಲ್ಲ")),
            "prep": str(d.get("Preperation method(Kannada)", "")).strip() or str(d.get("Preparation_method", "ಲಭ್ಯವಿಲ್ಲ")),
        }
    return {
        "lbl_local": "Local / Kannada Name",
        "lbl_parts": "Parts Used",
        "lbl_area": "Grown Area",
        "lbl_uses": "Medicinal Uses",
        "lbl_prep": "Preparation Method (English)",
        "local_name": kn_name,
        "parts": str(d.get("Parts_used", "N/A")).strip() or "N/A",
        "area": str(d.get("Grown_Area", "N/A")).strip() or "N/A",
        "uses": str(d.get("Uses", "N/A")).strip() or "N/A",
        "prep": str(d.get("Preparation_method", "N/A")).strip() or "N/A",
    }


def safety_text(name, conf, info_lang):
    if name in TOXIC_ADVISORIES:
        return TOXIC_ADVISORIES[name][1] if info_lang == "Kannada" else TOXIC_ADVISORIES[name][0]
    if info_lang == "Kannada":
        return (
            f"ಗುರುತಿಸುವಿಕೆಯ ವಿಶ್ವಾಸಾರ್ಹತೆ {conf:.1f}% ಆಗಿದೆ. ಕೇವಲ AI ಫಲಿತಾಂಶದ ಆಧಾರದ ಮೇಲೆ ಯಾವುದೇ ಸಸ್ಯವನ್ನು "
            "ಸೇವಿಸಬೇಡಿ. ಬಳಸುವ ಮೊದಲು ಅರ್ಹ ಸಸ್ಯಶಾಸ್ತ್ರಜ್ಞರು ಅಥವಾ ವೈದ್ಯರನ್ನು ಸಂಪರ್ಕಿಸಿ."
        )
    return (
        f"Identification confidence is {conf:.1f}%. Do not consume any plant based only on an AI prediction. "
        "Confirm species and plant part with a qualified botanist or healthcare professional."
    )


def render_voice_player(plant_name, d):
    """Farmer-friendly Kannada & English browser voice readout (zero API keys needed)."""
    en_info = get_plant_info(d, "English")
    kn_info = get_plant_info(d, "Kannada")
    en_speech = (
        f"Identified plant: {plant_name}. Local name: {en_info['local_name']}. "
        f"Parts used: {en_info['parts']}. Medicinal uses: {en_info['uses']}. "
        f"Preparation method: {en_info['prep']}"
    )
    kn_speech = (
        f"ಗುರುತಿಸಲಾದ ಸಸ್ಯ {en_info['local_name']}. "
        f"ಬಳಸುವ ಭಾಗಗಳು: {kn_info['parts']}. "
        f"ಔಷಧೀಯ ಉಪಯೋಗಗಳು: {kn_info['uses']}. "
        f"ತಯಾರಿಕಾ ವಿಧಾನ: {kn_info['prep']}"
    )
    # Escape </script> defensively while embedding safely in JS variables (never inside HTML onclick quotes)
    en_js = json.dumps(en_speech).replace("</", "<\\/")
    kn_js = json.dumps(kn_speech).replace("</", "<\\/")

    components.html(
        f"""
        <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;
                    background:#F3F7F2;border:1px solid #D3E3D0;border-radius:14px;
                    padding:12px 14px;font-family:'Plus Jakarta Sans','Noto Sans Kannada',sans-serif;">
            <span style="font-weight:800;font-size:13px;color:#14532D;">🔊 Farmer Voice Support:</span>
            <button type="button" onclick="speakLang('kn')"
                style="background:#14532D;color:#fff;border:none;border-radius:10px;padding:8px 14px;font-weight:700;cursor:pointer;font-size:13px;">
                ▶ ಕನ್ನಡದಲ್ಲಿ ಕೇಳಿ (Kannada Voice)
            </button>
            <button type="button" onclick="speakLang('en')"
                style="background:#FFFFFF;color:#14532D;border:1px solid #B7D8B2;border-radius:10px;padding:8px 14px;font-weight:700;cursor:pointer;font-size:13px;">
                ▶ Listen in English
            </button>
            <button type="button" onclick="stopSpeech()"
                style="background:#FEE2E2;color:#B91C1C;border:1px solid #FCA5A5;border-radius:10px;padding:8px 12px;font-weight:700;cursor:pointer;font-size:13px;">
                ⏹ Stop
            </button>
            <span id="vstat" style="font-size:12px;color:#4C6555;font-weight:600;width:100%;"></span>
        </div>
        <script>
        const KN_TEXT = {kn_js};
        const EN_TEXT = {en_js};
        let cachedVoices = [];

        function loadVoices() {{
            if ('speechSynthesis' in window) {{
                cachedVoices = window.speechSynthesis.getVoices() || [];
            }}
        }}
        loadVoices();
        if ('speechSynthesis' in window && window.speechSynthesis.onvoiceschanged !== undefined) {{
            window.speechSynthesis.onvoiceschanged = loadVoices;
        }}

        function stopSpeech() {{
            if ('speechSynthesis' in window) window.speechSynthesis.cancel();
            document.getElementById('vstat').textContent = 'Stopped.';
        }}

        function speakLang(mode) {{
            const stat = document.getElementById('vstat');
            if (!('speechSynthesis' in window)) {{
                stat.textContent = 'Browser voice is not supported here. Try Microsoft Edge or Chrome.';
                return;
            }}
            loadVoices();
            window.speechSynthesis.cancel();

            const text = mode === 'kn' ? KN_TEXT : EN_TEXT;
            const langCode = mode === 'kn' ? 'kn-IN' : 'en-IN';
            const prefix = mode === 'kn' ? 'kn' : 'en';

            const utter = new SpeechSynthesisUtterance(text);
            utter.lang = langCode;
            utter.rate = 0.92;

            let match = cachedVoices.find(v => v.lang && v.lang.toLowerCase() === langCode.toLowerCase());
            if (!match) {{
                match = cachedVoices.find(v => v.lang && v.lang.toLowerCase().startsWith(prefix));
            }}
            if (match) {{
                utter.voice = match;
            }} else if (mode === 'kn') {{
                stat.textContent = 'No Kannada voice pack in this browser — open in Microsoft Edge for built-in Kannada voice, or click Listen in English.';
            }}

            utter.onstart = () => {{
                stat.textContent = mode === 'kn' ? '🔊 ಕನ್ನಡದಲ್ಲಿ ಓದುತ್ತಿದೆ (Speaking Kannada)...' : '🔊 Speaking in English...';
            }};
            utter.onend = () => {{ stat.textContent = '✅ Finished.'; }};
            utter.onerror = (e) => {{
                stat.textContent = 'Voice error (' + (e.error || 'unavailable') + '). Try Microsoft Edge for Kannada voice.';
            }};

            // Small delay after cancel() avoids Chrome silent-drop bug
            setTimeout(() => window.speechSynthesis.speak(utter), 60);
        }}
        </script>
        """,
        height=115,
    )

def evidence_links(name):
    q = name.replace(" ", "+")
    return [
        ("PubMed", f"https://pubmed.ncbi.nlm.nih.gov/?term={q}"),
        ("Google Scholar", f"https://scholar.google.com/scholar?q={q}+medicinal+plant"),
        ("GBIF Taxonomy", f"https://www.gbif.org/species/search?q={q}"),
    ]


def assistant_answer(question, df, info_lang="English"):
    q = question.lower().strip()
    if not q:
        return "Ask about any plant, common name (Tulsi, Neem, Ashwagandha), or symptom (cough, skin, fever)."

    matched = None
    for alias, sci_name in COMMON_ALIASES.items():
        if alias in q:
            m = df[df["Scientific_name"].astype(str).str.lower() == sci_name.lower()]
            if not m.empty:
                matched = m.iloc[0]
                break

    if matched is None:
        for _, r in df.iterrows():
            sci = str(r.get("Scientific_name", "")).strip()
            kn = str(r.get("Kannada Name", "")).strip()
            sci_parts = [p for p in sci.lower().split() if len(p) >= 4]
            if (sci and sci.lower() in q) or (kn and kn.lower() in q) or any(p in q for p in sci_parts):
                matched = r
                break

    if matched is None:
        tokens = [w.strip("?,.'\"") for w in q.split() if len(w.strip("?,.'\"")) >= 4]
        names = df["Scientific_name"].astype(str).tolist() + df["Kannada Name"].astype(str).tolist()
        low = {n.lower(): n for n in names if n.strip()}
        for tok in tokens:
            close = difflib.get_close_matches(tok, list(low.keys()), n=1, cutoff=0.82)
            if close:
                orig = low[close[0]]
                m = df[(df["Scientific_name"].astype(str) == orig) | (df["Kannada Name"].astype(str) == orig)]
                if not m.empty:
                    matched = m.iloc[0]
                    break

    if matched is not None:
        name = str(matched["Scientific_name"])
        info = get_plant_info(matched.to_dict(), info_lang)
        return (
            f"**{name}** *({info['local_name']})*\n\n"
            f"- **{info['lbl_parts']}:** {info['parts']}\n"
            f"- **{info['lbl_uses']}:** {info['uses']}\n"
            f"- **{info['lbl_area']}:** {info['area']}\n"
            f"- **{info['lbl_prep']}:** {info['prep']}"
        )

    stop = {"which", "what", "plant", "plants", "herb", "herbs", "help", "helps", "good", "used", "uses", "with", "about", "tell", "best", "cure", "treat", "medicinal", "for", "the", "and", "are"}
    kws = [w.strip("?,.'\"") for w in q.split() if len(w.strip("?,.'\"")) >= 3 and w.strip("?,.'\"") not in stop]
    if kws:
        mask = pd.Series(False, index=df.index)
        for kw in kws:
            mask |= (
                df["Uses"].astype(str).str.contains(kw, case=False, na=False)
                | df["Parts_used"].astype(str).str.contains(kw, case=False, na=False)
                | df["Preparation_method"].astype(str).str.contains(kw, case=False, na=False)
            )
        hits = df[mask].head(6)
        if not hits.empty:
            lines = [f"Found **{int(mask.sum())}** matching plants (showing top {len(hits)}):"]
            for _, r in hits.iterrows():
                u_val = r["Uses_kn"] if (info_lang == "Kannada" and "Uses_kn" in r) else r["Uses"]
                lines.append(f"- **{r['Scientific_name']}** ({r['Kannada Name']}) — {u_val}")
            return "\n".join(lines)

    return "No match found. Try a plant name (*Tulsi*, *Neem*, *Aloe vera*) or symptom (*cough*, *fever*, *skin*, *diabetes*)."


# ---------------------------------------------------------------------------
# App Boot & Top Command Bar (UI Always Stays Clean English!)
# ---------------------------------------------------------------------------
inject_light_studio_css()

_db_ok = True
try:
    db_init()
except Exception:
    _db_ok = False

df = load_data()
idx_to_class = load_classes()
obs_df = read_table("observations") if _db_ok else pd.DataFrame()
rev_df = read_table("expert_reviews") if _db_ok else pd.DataFrame()
val_df = read_table("validation_logs") if _db_ok else pd.DataFrame()
fb_df = read_table("farmer_feedback") if _db_ok else pd.DataFrame()

if "nav" not in st.session_state:
    st.session_state["nav"] = "Home"
if "info_lang" not in st.session_state:
    st.session_state["info_lang"] = "English"

# Top Command Bar
st.markdown(
    f"""
    <div class="topbar">
        <div class="brand">
            <div class="brand-logo">🌿</div>
            <div>
                <div class="brand-title">PLANTMED Studio</div>
                <div class="brand-sub">Light Botanical AI • InceptionV3 • 100 Medicinal Species • English & ಕನ್ನಡ Plant Info</div>
            </div>
        </div>
        <div class="live-pill">● Ready • {len(idx_to_class)} Classes Loaded</div>
    </div>
    """,
    unsafe_allow_html=True,
)

NAV_ITEMS = [
    "Home",
    "Identify Plant",
    "Plant Explorer",
    "AI Assistant",
    "GPS Field Map",
    "Expert Review",
    "Farmer Feedback",
    "Analytics & Power BI",
]

nav = st.radio(
    "Navigation",
    NAV_ITEMS,
    index=NAV_ITEMS.index(st.session_state["nav"]),
    horizontal=True,
    label_visibility="collapsed",
)
st.session_state["nav"] = nav

# ---------------------------------------------------------------------------
# 1. HOME (Light Botanical Bento Grid)
# ---------------------------------------------------------------------------
if nav == "Home":
    st.markdown(
        """
        <div class="hero-bento">
            <div class="hero-tag">LIGHT BOTANICAL BENTO STUDIO • FINAL YEAR PROJECT</div>
            <h1>AI Medicinal Plant Identification & Farmer Knowledge Platform</h1>
            <p>Classify 100 medicinal plant species using InceptionV3, translate identified plant details into
            complete Kannada with one click, listen via farmer-friendly Kannada voice readout, map GPS sightings,
            validate real-world accuracy, collect farmer feedback, and export Power BI-ready analytics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_btn1, c_btn2, _ = st.columns([1.2, 1.2, 2.6])
    if c_btn1.button("📸 Identify a Plant", type="primary", use_container_width=True):
        st.session_state["nav"] = "Identify Plant"
        st.rerun()
    if c_btn2.button("📊 Open Analytics & Power BI", type="secondary", use_container_width=True):
        st.session_state["nav"] = "Analytics & Power BI"
        st.rerun()

    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    ver_cnt = int((rev_df["status"] == "Verified").sum()) if not rev_df.empty else 0
    val_acc = f"{(val_df['is_correct'].mean() * 100):.1f}%" if not val_df.empty else "—"
    k1.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Trained Species</div><div class="kpi-num">{len(idx_to_class)}</div><div class="kpi-sub">InceptionV3 • 224×224 RGB</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Field GPS Sightings</div><div class="kpi-num">{len(obs_df)}</div><div class="kpi-sub">Mapped in SQLite</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Real-World Accuracy</div><div class="kpi-num">{val_acc}</div><div class="kpi-sub">{len(val_df)} field tests logged</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Expert Verified</div><div class="kpi-num">{ver_cnt}</div><div class="kpi-sub">{len(fb_df)} farmer reports</div></div>', unsafe_allow_html=True)

    st.write("")
    b1, b2 = st.columns([1.4, 1])
    with b1:
        st.markdown(
            """
            <div class="bento-card">
                <div class="flbl">KEY CAPABILITIES</div>
                <h3 style="margin:0 0 0.8rem 0;">Built for Field Use & Academic Review</h3>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.75rem;">
                    <div class="bento-soft"><b>🌐 Plant-Only Kannada Translation</b><br><span style="font-size:0.85rem;color:#4C6555;">UI stays clean English; toggle identified plant details to full Kannada anytime.</span></div>
                    <div class="bento-soft"><b>🔊 Kannada Voice Readout</b><br><span style="font-size:0.85rem;color:#4C6555;">Farmer-friendly audio playback of plant uses and preparation in Kannada & English.</span></div>
                    <div class="bento-soft"><b>✅ Real-World Validation</b><br><span style="font-size:0.85rem;color:#4C6555;">Mark real-world camera/upload predictions Correct or Wrong to track live accuracy.</span></div>
                    <div class="bento-soft"><b>📊 Power BI Export Ready</b><br><span style="font-size:0.85rem;color:#4C6555;">Download structured CSV datasets directly for Power BI Desktop dashboards.</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            """
            <div class="bento-card">
                <div class="flbl">SAFETY & VERIFICATION</div>
                <h3 style="margin:0 0 0.65rem 0;">Botanical Guardrails</h3>
                <ul style="margin:0;padding-left:1.15rem;color:#4C6555;line-height:1.8;font-size:0.9rem;">
                    <li><b>12 Toxic Plant Advisories:</b> Bilingual warnings for potent species (<i>Abrus precatorius</i>, <i>Datura metal</i>, <i>Gloriosa superba</i>, <i>Calotropis</i>).</li>
                    <li><b>GPS + Expert Loop:</b> Sightings link directly to botanist verification records.</li>
                    <li><b>Farmer Feedback System:</b> Village-level reporting and star ratings saved in SQLite.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# 2. IDENTIFY PLANT (Plant-Only Kannada Toggle + Voice + Real-World Validation)
# ---------------------------------------------------------------------------
elif nav == "Identify Plant":
    st.markdown("### 📸 Identify a Medicinal Plant")
    st.info("Upload or capture a clear plant image. All navigation stays in English—use the language toggle on the result card to translate the plant information into Kannada or listen with Kannada voice.")

    left_col, right_col = st.columns([1, 1.45], gap="large")

    with left_col:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        src = st.radio("Image Source", ["Upload Photo", "Live Camera"], horizontal=True)
        uploaded = (
            st.file_uploader("Choose a plant image", type=["jpg", "jpeg", "png", "webp"])
            if src == "Upload Photo"
            else st.camera_input("Capture a plant photo")
        )

        if uploaded is not None:
            img_hash = hashlib.md5(uploaded.getvalue()).hexdigest()
            if st.session_state.get("last_img_hash") != img_hash:
                st.session_state["last_img_hash"] = img_hash
                st.session_state.pop("prediction", None)

            img, arr = prepare_image(uploaded)
            st.image(img, caption="Selected Plant Image", use_container_width=True)

            if st.button("🔍 Identify Plant", type="primary", use_container_width=True):
                try:
                    with st.spinner("Running InceptionV3 classification..."):
                        model = load_model()
                        probs = model.predict(arr, verbose=0)[0]
                    top_ids = np.argsort(probs)[::-1][:5]
                    st.session_state["prediction"] = [
                        {
                            "Scientific Name": idx_to_class[int(i)],
                            "Confidence (%)": round(float(probs[i]) * 100, 2),
                        }
                        for i in top_ids
                    ]
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
        else:
            st.session_state.pop("prediction", None)
            st.session_state.pop("last_img_hash", None)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        if "prediction" in st.session_state:
            results = st.session_state["prediction"]
            top = results[0]
            name = top["Scientific Name"]
            conf = top["Confidence (%)"]
            d = plant_details(df, name)
            status_txt, status_kind, bar_color = confidence_meta(conf)

            # Plant-Info-ONLY Language Toggle (UI stays English!)
            tog1, tog2 = st.columns(2)
            if tog1.button(
                "English Plant Info",
                type="primary" if st.session_state["info_lang"] == "English" else "secondary",
                use_container_width=True,
            ):
                st.session_state["info_lang"] = "English"
                st.rerun()
            if tog2.button(
                "🌐 ಕನ್ನಡ ಮಾಹಿತಿ (Kannada Plant Info)",
                type="primary" if st.session_state["info_lang"] == "Kannada" else "secondary",
                use_container_width=True,
            ):
                st.session_state["info_lang"] = "Kannada"
                st.rerun()

            info_lang = st.session_state["info_lang"]

            st.markdown(
                f"""
                <div class="result-banner">
                    <div class="flbl">TOP AI IDENTIFICATION</div>
                    <h2 style="margin:0 0 0.2rem 0;color:#0F2417;">🌿 {name}</h2>
                    <div style="font-size:1.08rem;font-weight:700;color:#14532D;">Confidence: {conf:.2f}%</div>
                    <div class="conf-track">
                        <div class="conf-fill" style="width:{min(max(conf, 2), 100):.1f}%;background:{bar_color};"></div>
                    </div>
                    <div class="badge-{status_kind}">{status_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if d:
                # Farmer-Friendly Kannada & English Voice Readout
                render_voice_player(name, d)

                info = get_plant_info(d, info_lang)
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(
                        f"""
                        <div class="bento-card">
                            <div class="flbl">{info['lbl_local']}</div>
                            <div class="fval"><b>{info['local_name']}</b></div>
                            <div class="flbl">{info['lbl_parts']}</div>
                            <div class="fval">{info['parts']}</div>
                            <div class="flbl">{info['lbl_area']}</div>
                            <div class="fval" style="margin-bottom:0;">{info['area']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c2:
                    st.markdown(
                        f"""
                        <div class="bento-card">
                            <div class="flbl">{info['lbl_uses']}</div>
                            <div class="fval">{info['uses']}</div>
                            <div class="flbl">{info['lbl_prep']}</div>
                            <div class="fval" style="margin-bottom:0;">{info['prep']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                s_msg = safety_text(name, conf, info_lang)
                if name in TOXIC_ADVISORIES:
                    st.error(f"☠️ {s_msg}")
                else:
                    st.warning(f"🛡️ {s_msg}")

                # Real-World Validation + Save GPS Observation
                with st.expander("✅ Validate Real-World Accuracy & Save to Field Log", expanded=True):
                    v1, v2, v3 = st.columns(3)
                    if _db_ok and v1.button("✅ Correct Prediction", use_container_width=True):
                        run_query(
                            "INSERT INTO validation_logs(created_at,predicted_plant,confidence,is_correct,actual_plant,source_note) VALUES(?,?,?,?,?,?)",
                            (utc_now(), name, conf, 1, name, src),
                        )
                        st.success("Logged as Verified Correct in Real-World Validation!")
                    if _db_ok and v2.button("❌ Wrong Prediction", use_container_width=True):
                        run_query(
                            "INSERT INTO validation_logs(created_at,predicted_plant,confidence,is_correct,actual_plant,source_note) VALUES(?,?,?,?,?,?)",
                            (utc_now(), name, conf, 0, "Needs correction", src),
                        )
                        st.warning("Logged as Incorrect for model accuracy tracking.")
                    if _db_ok and v3.button("🗺️ Save to GPS Field Log", use_container_width=True):
                        run_query(
                            "INSERT INTO observations(created_at,plant,confidence,latitude,longitude,notes) VALUES(?,?,?,?,?,?)",
                            (utc_now(), name, conf, None, None, f"Identified via {src}"),
                        )
                        st.success("Saved! Attach GPS coordinates on the GPS Field Map page.")

                links_md = " · ".join(f"[{lbl}]({url})" for lbl, url in evidence_links(name))
                st.markdown(f"**Research Links:** {links_md}")

            st.markdown("#### Top 5 Predictions")
            st.dataframe(pd.DataFrame(results), hide_index=True, use_container_width=True)
        else:
            st.markdown(
                """
                <div class="bento-card" style="text-align:center;padding:3.2rem 1.6rem;">
                    <div style="font-size:2.8rem;margin-bottom:0.5rem;">🍃</div>
                    <h3 style="margin:0 0 0.45rem 0;">Ready for Plant Identification</h3>
                    <p style="color:#4C6555;margin:0;">Upload or capture a leaf photo on the left, click <b>Identify Plant</b>, then toggle <b>Kannada Plant Info</b> or click <b>Kannada Voice</b> to hear the medicinal details.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# 3. PLANT EXPLORER
# ---------------------------------------------------------------------------
elif nav == "Plant Explorer":
    st.markdown("### 🌿 Medicinal Plant Explorer (100 Species)")
    s_col, l_col = st.columns([3.5, 1.2])
    query = s_col.text_input("Search", placeholder="Search scientific name, Kannada name, symptom (cough, skin, fever)...", label_visibility="collapsed")
    exp_lang = l_col.radio("Plant Info Language", ["English", "Kannada"], horizontal=True, label_visibility="collapsed")

    filtered = (
        df
        if not query
        else df[df.astype(str).apply(lambda col: col.str.contains(query, case=False, na=False)).any(axis=1)]
    )
    st.caption(f"Showing {len(filtered)} of {len(df)} species")

    selected = st.selectbox("Inspect Full Plant Card", ["— Select a plant —"] + filtered["Scientific_name"].astype(str).tolist())
    if selected != "— Select a plant —":
        d = plant_details(df, selected)
        info = get_plant_info(d, exp_lang)
        render_voice_player(selected, d)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f"""
                <div class="bento-card">
                    <h3 style="margin:0 0 0.65rem 0;">🌿 {selected}</h3>
                    <div class="flbl">{info['lbl_local']}</div><div class="fval"><b>{info['local_name']}</b></div>
                    <div class="flbl">{info['lbl_parts']}</div><div class="fval">{info['parts']}</div>
                    <div class="flbl">{info['lbl_area']}</div><div class="fval" style="margin-bottom:0;">{info['area']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="bento-card">
                    <div class="flbl">{info['lbl_uses']}</div><div class="fval">{info['uses']}</div>
                    <div class="flbl">{info['lbl_prep']}</div><div class="fval" style="margin-bottom:0;">{info['prep']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    disp_cols = (
        ["Class_Index", "Scientific_name", "Kannada Name", "Parts_used_kn", "Uses_kn", "Grown_Area_kn"]
        if (exp_lang == "Kannada" and "Uses_kn" in filtered.columns)
        else ["Class_Index", "Scientific_name", "Kannada Name", "Parts_used", "Uses", "Grown_Area"]
    )
    st.dataframe(filtered[disp_cols], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 4. AI ASSISTANT
# ---------------------------------------------------------------------------
elif nav == "AI Assistant":
    st.markdown("### 🤖 PLANTMED Knowledge Assistant")
    a_lang = st.radio("Reply Plant Info Language", ["English", "Kannada"], horizontal=True)

    if "chat" not in st.session_state:
        st.session_state["chat"] = [
            ("assistant", "Ask me about any plant by scientific name, Kannada name, common name (*Tulsi*, *Neem*, *Ashwagandha*), or symptom (*cough*, *skin*, *fever*, *diabetes*).")
        ]

    q_cols = st.columns(4)
    for col, qp in zip(q_cols, ["Uses of Tulsi", "Plants for cough", "Preparation of Aloe vera", "Uses of Neem"]):
        if col.button(qp, use_container_width=True):
            st.session_state["chat"].append(("user", qp))
            st.session_state["chat"].append(("assistant", assistant_answer(qp, df, a_lang)))
            st.rerun()

    for role, msg in st.session_state["chat"]:
        st.chat_message(role).markdown(msg)

    user_q = st.chat_input("Ask about a plant, symptom, or preparation...")
    if user_q:
        st.session_state["chat"].append(("user", user_q))
        st.session_state["chat"].append(("assistant", assistant_answer(user_q, df, a_lang)))
        st.rerun()

# ---------------------------------------------------------------------------
# 5. GPS FIELD MAP
# ---------------------------------------------------------------------------
elif nav == "GPS Field Map":
    st.markdown("### 🗺️ GPS-Based Plant Observation Mapping")
    if not _db_ok:
        st.error("SQLite database unavailable.")
    else:
        t_add, t_edit = st.tabs(["➕ Log New GPS Sighting", "📍 Attach GPS to Saved AI Identification"])
        with t_add:
            c1, c2 = st.columns([1.2, 1])
            with c1:
                plant = st.selectbox("Plant Species", df["Scientific_name"].astype(str).tolist(), key="gps_p")
                district = st.selectbox("Quick-Pick Karnataka District", list(KARNATAKA_DISTRICTS.keys()))
                notes = st.text_area("Observation Notes", placeholder="e.g. Healthy mature shrub found near farm boundary")
            with c2:
                d_lat, d_lon = KARNATAKA_DISTRICTS[district]
                lat = st.number_input("Latitude", value=d_lat, format="%.6f")
                lon = st.number_input("Longitude", value=d_lon, format="%.6f")
                if st.button("Save GPS Observation", type="primary", use_container_width=True):
                    run_query(
                        "INSERT INTO observations(created_at,plant,confidence,latitude,longitude,notes) VALUES(?,?,?,?,?,?)",
                        (utc_now(), plant, None, lat, lon, f"[{district}] {notes}".strip()),
                    )
                    st.success("GPS observation saved and mapped!")
                    st.rerun()

        with t_edit:
            obs_df = read_table("observations")
            if obs_df.empty:
                st.info("No saved observations yet.")
            else:
                opts = {f"#{int(r['id'])} — {r['plant']} ({r['created_at']})": int(r["id"]) for _, r in obs_df.iterrows()}
                picked = st.selectbox("Select Saved Observation", list(opts.keys()))
                oid = opts[picked]
                row = obs_df[obs_df["id"] == oid].iloc[0]
                dist_e = st.selectbox("Quick-Pick District", list(KARNATAKA_DISTRICTS.keys()), key="ed_dist")
                e_lat_def, e_lon_def = KARNATAKA_DISTRICTS[dist_e]
                e1, e2 = st.columns(2)
                n_lat = e1.number_input("Latitude", value=float(row["latitude"]) if pd.notna(row["latitude"]) else e_lat_def, format="%.6f", key="el")
                n_lon = e2.number_input("Longitude", value=float(row["longitude"]) if pd.notna(row["longitude"]) else e_lon_def, format="%.6f", key="elo")
                n_notes = st.text_input("Notes", value=str(row["notes"] or ""), key="en")
                if st.button("Update Observation GPS", type="primary"):
                    run_query("UPDATE observations SET latitude=?, longitude=?, notes=? WHERE id=?", (n_lat, n_lon, n_notes, oid))
                    st.success(f"GPS updated for Observation #{oid}.")
                    st.rerun()

        obs_df = read_table("observations")
        if not obs_df.empty:
            mapped = obs_df.dropna(subset=["latitude", "longitude"])
            if not mapped.empty:
                st.map(mapped.rename(columns={"latitude": "lat", "longitude": "lon"})[["lat", "lon"]])
            else:
                st.info("Attach GPS coordinates above to plot sightings on the map.")
            st.dataframe(obs_df, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# 6. EXPERT VERIFICATION
# ---------------------------------------------------------------------------
elif nav == "Expert Review":
    st.markdown("### 👨‍🔬 Botanist & Expert Verification Workflow")
    if not _db_ok:
        st.error("SQLite database unavailable.")
    else:
        obs_df = read_table("observations")
        choices = {"None (General Species Review)": None}
        for _, r in obs_df.iterrows():
            choices[f"Obs #{int(r['id'])} — {r['plant']} ({r['created_at']})"] = int(r["id"])

        r1, r2 = st.columns(2)
        with r1:
            lk = st.selectbox("Link to Field Observation", list(choices.keys()))
            lk_id = choices[lk]
            p_idx = 0
            if lk_id is not None:
                lp = obs_df[obs_df["id"] == lk_id].iloc[0]["plant"]
                names = df["Scientific_name"].astype(str).tolist()
                if lp in names:
                    p_idx = names.index(lp)
            plant = st.selectbox("Plant Species", df["Scientific_name"].astype(str).tolist(), index=p_idx)
            reviewer = st.text_input("Expert Name / Institution", placeholder="e.g. Dr. K. Rao, Dept. of Botany")
        with r2:
            status = st.selectbox("Verification Status", ["Verified", "Pending", "Needs more evidence", "Rejected"])
            comments = st.text_area("Botanical Evidence & Notes")
            if st.button("Submit Expert Review", type="primary", use_container_width=True):
                if reviewer.strip():
                    run_query(
                        "INSERT INTO expert_reviews(created_at,observation_id,plant,reviewer,status,comments) VALUES(?,?,?,?,?,?)",
                        (utc_now(), lk_id, plant, reviewer.strip(), status, comments.strip()),
                    )
                    if lk_id is not None:
                        run_query("UPDATE observations SET verified=? WHERE id=?", (1 if status == "Verified" else 0, lk_id))
                    st.success("Expert review saved and observation verification status updated!")
                    st.rerun()
                else:
                    st.error("Please enter the expert's name.")

        rev_df = read_table("expert_reviews")
        if not rev_df.empty:
            st.dataframe(rev_df, hide_index=True, use_container_width=True)
        else:
            st.info("No expert reviews logged yet.")

# ---------------------------------------------------------------------------
# 7. FARMER FEEDBACK & REPORTING SYSTEM
# ---------------------------------------------------------------------------
elif nav == "Farmer Feedback":
    st.markdown("### 🌾 Farmer Feedback & Field Reporting System")
    st.caption("Farmers and field users can rate identification accuracy, report wrong predictions, or contribute traditional regional knowledge.")

    if not _db_ok:
        st.error("SQLite database unavailable.")
    else:
        f1, f2 = st.columns(2)
        with f1:
            farmer_name = st.text_input("Farmer / User Name", placeholder="e.g. Ramesh Gowda")
            district = st.selectbox("District / Region", list(KARNATAKA_DISTRICTS.keys())[1:])
            plant = st.selectbox("Related Plant Species", df["Scientific_name"].astype(str).tolist(), key="fb_plant")
        with f2:
            category = st.selectbox("Report Type", ["Accurate & Helpful", "Wrong Identification", "Traditional Use Suggestion", "Kannada Translation Feedback", "App Issue"])
            rating = st.slider("Usefulness Rating (1 = Poor, 5 = Excellent)", 1, 5, 5)
            message = st.text_area("Feedback / Field Report")
            if st.button("Submit Farmer Feedback", type="primary", use_container_width=True):
                if farmer_name.strip() and message.strip():
                    run_query(
                        "INSERT INTO farmer_feedback(created_at,farmer_name,district,plant,rating,category,message) VALUES(?,?,?,?,?,?,?)",
                        (utc_now(), farmer_name.strip(), district, plant, int(rating), category, message.strip()),
                    )
                    st.success("Thank you! Your farmer feedback report has been recorded.")
                    st.rerun()
                else:
                    st.error("Please enter both your name and feedback message.")

        fb_df = read_table("farmer_feedback")
        if not fb_df.empty:
            st.markdown("#### Recent Farmer Reports")
            st.dataframe(fb_df, hide_index=True, use_container_width=True)
        else:
            st.info("No farmer feedback submitted yet.")

# ---------------------------------------------------------------------------
# 8. ANALYTICS & POWER BI DASHBOARD
# ---------------------------------------------------------------------------
elif nav == "Analytics & Power BI":
    st.markdown("### 📊 Analytics & Power BI Integration Hub")

    obs_df = read_table("observations") if _db_ok else pd.DataFrame()
    rev_df = read_table("expert_reviews") if _db_ok else pd.DataFrame()
    val_df = read_table("validation_logs") if _db_ok else pd.DataFrame()
    fb_df = read_table("farmer_feedback") if _db_ok else pd.DataFrame()

    ai_obs = obs_df.dropna(subset=["confidence"]) if not obs_df.empty else pd.DataFrame()
    avg_conf = f"{ai_obs['confidence'].mean():.1f}%" if not ai_obs.empty else "—"
    val_acc = f"{(val_df['is_correct'].mean() * 100):.1f}%" if not val_df.empty else "—"
    avg_rating = f"{fb_df['rating'].mean():.1f} / 5" if not fb_df.empty else "—"

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Species Database</div><div class="kpi-num">{len(df)}</div><div class="kpi-sub">100% Bilingual</div></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Avg AI Confidence</div><div class="kpi-num">{avg_conf}</div><div class="kpi-sub">{len(ai_obs)} AI scans</div></div>', unsafe_allow_html=True)
    m3.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Real-World Accuracy</div><div class="kpi-num">{val_acc}</div><div class="kpi-sub">{len(val_df)} field validations</div></div>', unsafe_allow_html=True)
    m4.markdown(f'<div class="kpi-card"><div class="kpi-lbl">Farmer Rating</div><div class="kpi-num">{avg_rating}</div><div class="kpi-sub">{len(fb_df)} reports</div></div>', unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Most Common Plant Parts Used (100 Species)")
        parts_s = df["Parts_used"].astype(str).str.split(",").explode().str.strip().str.title().replace("", np.nan).dropna().value_counts().head(10)
        st.bar_chart(parts_s, color="#14532D")
    with c2:
        st.markdown("#### Top Documented Medicinal Uses")
        uses_s = df["Uses"].astype(str).str.split(",").explode().str.strip().str.title().replace("", np.nan).dropna().value_counts().head(10)
        st.bar_chart(uses_s, color="#16A34A")

    if not obs_df.empty or not val_df.empty:
        f1, f2 = st.columns(2)
        with f1:
            st.markdown("#### Field Observations by Species")
            if not obs_df.empty:
                st.bar_chart(obs_df["plant"].value_counts().head(10), color="#15803D")
        with f2:
            st.markdown("#### AI Confidence Trend")
            if not ai_obs.empty:
                st.line_chart(ai_obs.sort_values("id")["confidence"].reset_index(drop=True), color="#14532D")

    # Power BI Export Section + Optional Live Power BI Embed
    st.markdown("---")
    st.markdown("#### 📈 Power BI Desktop Export & Live Embed")
    st.caption("Download clean CSV tables below to connect directly to Power BI Desktop (Get Data → Text/CSV), or paste a Power BI 'Publish to web' URL to embed it live.")

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("⬇ Species Master (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "plantmed_species.csv", "text/csv", use_container_width=True)
    d2.download_button("⬇ GPS Observations (CSV)", obs_df.to_csv(index=False).encode("utf-8-sig"), "plantmed_observations.csv", "text/csv", use_container_width=True)
    d3.download_button("⬇ Validation Logs (CSV)", val_df.to_csv(index=False).encode("utf-8-sig"), "plantmed_validation.csv", "text/csv", use_container_width=True)
    d4.download_button("⬇ Farmer Feedback (CSV)", fb_df.to_csv(index=False).encode("utf-8-sig"), "plantmed_farmer_feedback.csv", "text/csv", use_container_width=True)

    pbi_url = st.text_input("Optional: Paste Power BI Embed URL to render live inside PLANTMED", placeholder="https://app.powerbi.com/view?r=...")
    if pbi_url.strip().startswith("https://app.powerbi.com/"):
        components.iframe(pbi_url.strip(), height=560, scrolling=True)

st.markdown('<div class="studio-footer">🌿 PLANTMED Studio • Educational & Research Prototype — Always verify with a qualified botanist or healthcare professional.</div>', unsafe_allow_html=True)