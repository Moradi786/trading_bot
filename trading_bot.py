
import asyncio
import logging
import os
import sqlite3
import time
import io
import json
from typing import Dict, Any, Optional, List, Tuple

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import aiohttp
import numpy as np
from datetime import datetime, timedelta, timezone
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import joblib
from telegram.error import Conflict, RetryAfter
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ParseMode
from aiohttp import web

try:
    from google import genai
    from google.genai import types
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# ==========================================================
# 0. Config - All API URLs from .env only
# ==========================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("SignalBot")
logging.getLogger("httpx").setLevel(logging.WARNING)  # avoid Telegram token URLs in info logs

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip().strip("\"'").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
COINMARKETCAP_API_KEY = os.getenv("COINMARKETCAP_API_KEY", "")
PORT = int(os.getenv("PORT", 8080))

# API URLs - مقادیر پیش‌فرض واقعی (در .env قابل تغییر)
BINANCE_FUTURES_KLINES_URL = os.getenv("BINANCE_FUTURES_KLINES_URL", "https://fapi.binance.com/fapi/v1/klines")
BINANCE_FUTURES_DEPTH_URL = os.getenv("BINANCE_FUTURES_DEPTH_URL", "https://fapi.binance.com/fapi/v1/depth")
BINANCE_FUTURES_TICKER_URL = os.getenv("BINANCE_FUTURES_TICKER_URL", "https://fapi.binance.com/fapi/v1/ticker/24hr")
BINANCE_SPOT_KLINES_URL = os.getenv("BINANCE_SPOT_KLINES_URL", "https://api.binance.com/api/v3/klines")
BINANCE_SPOT_DEPTH_URL = os.getenv("BINANCE_SPOT_DEPTH_URL", "https://api.binance.com/api/v3/depth")
BYBIT_KLINES_URL = os.getenv("BYBIT_KLINES_URL", "https://api.bybit.com/v5/market/kline")
BYBIT_DEPTH_URL = os.getenv("BYBIT_DEPTH_URL", "https://api.bybit.com/v5/market/orderbook/level1")
OKX_KLINES_URL = os.getenv("OKX_KLINES_URL", "https://www.okx.com/api/v5/market/candles")
OKX_DEPTH_URL = os.getenv("OKX_DEPTH_URL", "https://www.okx.com/api/v5/market/books")
BITGET_FUTURES_DEPTH_URL = os.getenv("BITGET_FUTURES_DEPTH_URL", "https://api.bitget.com/api/v2/mix/market/orderbook")
BITGET_SPOT_DEPTH_URL = os.getenv("BITGET_SPOT_DEPTH_URL", "https://api.bitget.com/api/v2/spot/market/orderbook")
COINMARKETCAP_URL = os.getenv("COINMARKETCAP_URL", "https://pro-api.coinmarketcap.com/v1/cryptocurrency/quotes/latest")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# Validate required API URLs
def validate_api_urls():
    required_urls = {
        "BINANCE_FUTURES_KLINES_URL": BINANCE_FUTURES_KLINES_URL,
        "BINANCE_FUTURES_DEPTH_URL": BINANCE_FUTURES_DEPTH_URL,
        "BINANCE_FUTURES_TICKER_URL": BINANCE_FUTURES_TICKER_URL,
    }
    missing = [k for k, v in required_urls.items() if not v]
    if missing:
        LOGGER.error("Missing required API URLs in .env: {}".format(", ".join(missing)))
        LOGGER.error("Please set all API URLs in your .env file")
        raise ValueError("Missing API URLs: {}".format(", ".join(missing)))
    LOGGER.info("All API URLs validated successfully")

# Allowed users (comma-separated Telegram IDs). Empty = allow all.
ALLOWED_USER_IDS_STR = os.getenv("ALLOWED_USER_IDS", "")
ALLOWED_USER_IDS = [int(x.strip()) for x in ALLOWED_USER_IDS_STR.split(",") if x.strip().isdigit()] if ALLOWED_USER_IDS_STR else []

# Check interval for market scanner (seconds, minimum 5)
CHECK_INTERVAL_SECONDS = max(5, int(os.getenv("CHECK_INTERVAL_SECONDS", "5")))

DB_NAME = "signal_bot.db"
MODEL_PATH = "ai_model_context_v2.joblib"
SCALER_PATH = "ai_scaler_context_v2.joblib"

# ============ ☁️ TURSO CLOUD DATABASE | دیتابیس ابری (دائمی - پاک نمی‌شود) ============
TURSO_DATABASE_URL = os.getenv("TURSO_DATABASE_URL", "")
TURSO_AUTH_TOKEN = os.getenv("TURSO_AUTH_TOKEN", "")
USE_TURSO = bool(TURSO_DATABASE_URL and TURSO_AUTH_TOKEN)
_turso_http_url = None
if USE_TURSO:
    try:
        import urllib.request as _urllib_req
        # آدرس را به https:// تبدیل کن — اتصال مستقیم HTTP (بدون WebSocket)
        _u = TURSO_DATABASE_URL.strip()
        for _scheme in ("libsql://", "wss://"):
            if _u.startswith(_scheme):
                _u = "https://" + _u[len(_scheme):]
        _turso_http_url = _u.rstrip("/") + "/v2/pipeline"
        LOGGER.info("Turso cloud database ready | دیتابیس ابری Turso آماده است ✅")
    except Exception as _te:
        LOGGER.error("Turso setup failed, using local DB: " + str(_te))
        USE_TURSO = False

def _turso_arg(v):
    """تبدیل مقدار پایتون به فرمت آرگومان Turso"""
    if v is None: return {"type": "null"}
    if isinstance(v, bool): return {"type": "integer", "value": "1" if v else "0"}
    if isinstance(v, int): return {"type": "integer", "value": str(v)}
    if isinstance(v, float): return {"type": "float", "value": v}
    return {"type": "text", "value": str(v)}

def _turso_val(cell):
    """تبدیل مقدار برگشتی Turso به پایتون"""
    t = cell.get("type")
    if t == "null": return None
    if t == "integer": return int(cell["value"])
    if t == "float": return float(cell["value"])
    return cell.get("value")

def _turso_execute(query: str, params: tuple = ()):
    """اجرای کوئری روی Turso از طریق HTTP pipeline — برمی‌گرداند (columns, rows)"""
    import urllib.request, json as _json
    body = _json.dumps({
        "requests": [
            {"type": "execute", "stmt": {"sql": query, "args": [_turso_arg(p) for p in params]}},
            {"type": "close"}
        ]
    }).encode()
    req = urllib.request.Request(
        _turso_http_url, data=body,
        headers={"Authorization": "Bearer " + TURSO_AUTH_TOKEN, "Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = _json.loads(resp.read().decode())
    results = data.get("results", [])
    r0 = results[0] if results else {}
    if r0.get("type") == "error":
        raise Exception("Turso SQL error: " + str(r0.get("error", {}).get("message")))
    res = (r0.get("response") or {}).get("result") or {}
    cols = [c.get("name") for c in res.get("cols", [])]
    rows = [tuple(_turso_val(c) for c in row) for row in res.get("rows", [])]
    return cols, rows

TIMEFRAMES = ["15m", "1h", "4h", "1d"]
MAX_SL_PERCENT = 2.0
# فیلتر کوین‌ها: فقط حجم ۲۴ ساعته بالاتر از این مقدار BTC
MIN_BTC_VOLUME = float(os.getenv("MIN_BTC_VOLUME", "250.0"))

# ==========================================================
# SIGNAL FILTERS - همه از .env خوانده می‌شوند
# فقط .env را عوض کن، به کد دست نزن
# ==========================================================
# حداکثر تعداد سیگنال در روز (0 = نامحدود)
MAX_DAILY_SIGNALS = int(os.getenv("MAX_DAILY_SIGNALS", "0"))
# حداقل اطمینان AI برای ارسال سیگنال (0.0 - 1.0)
MIN_AI_CONFIDENCE = float(os.getenv("MIN_AI_CONFIDENCE", "0.55"))
# حداقل احتمال نهایی AI برای ارسال (فقط وقتی مدل آموزش دیده) — قابل تنظیم از .env
MIN_AI_SEND_PROB = float(os.getenv("MIN_AI_SEND_PROB", "0.55"))
# ============ 🤖 خودآموزی خودکار ============
# ربات خودش بر اساس قیمت، نتیجهٔ سیگنال‌ها را تشخیص می‌دهد و مدل AI را خودکار آموزش می‌دهد
AUTO_LEARN_ENABLED = os.getenv("AUTO_LEARN_ENABLED", "true").lower() == "true"
AUTO_LEARN_CHECK_MINUTES = int(os.getenv("AUTO_LEARN_CHECK_MINUTES", "5"))   # هر چند دقیقه بررسی شود
AUTO_LEARN_MIN_MINUTES = int(os.getenv("AUTO_LEARN_MIN_MINUTES", "10"))      # حداقل سن سیگنال برای داوری
AUTO_LEARN_MAX_HOURS = int(os.getenv("AUTO_LEARN_MAX_HOURS", "24"))          # بعد از این مدت با قیمت فعلی داوری شود
# حداقل ADX (قدرت ترند) — 0 = غیرفعال
MIN_ADX = float(os.getenv("MIN_ADX", "0"))
# فیلتر هم‌جهتی با روند 4H — سیگنال برخلاف روند بلندمدت فرستاده نشود (از .env)
REQUIRE_MTF_ALIGNMENT = os.getenv("REQUIRE_MTF_ALIGNMENT", "true").lower() == "true"
# فیلتر جهت ترند بیت‌کوین (true/false)
FILTER_BTC_TREND = os.getenv("FILTER_BTC_TREND", "true").lower() == "true"
# کوین‌هایی که برخلاف بیت‌کوین حرکت می‌کنند — از فیلتر روند BTC معاف‌اند (نام بدون USDT، با کاما)
BTC_TREND_EXCEPTIONS = {s.strip().upper() for s in os.getenv("BTC_TREND_EXCEPTIONS", "").split(",") if s.strip()}
# فاصله بین دو سیگنال یک کوین (به دقیقه)
SIGNAL_COOLDOWN_MINUTES = int(os.getenv("SIGNAL_COOLDOWN_MINUTES", "240"))
# فیلتر AI حتی وقتی مدل هنوز آموزش ندیده — سیگنال با امتیاز زیر حد ارسال نمی‌شود
AI_FILTER_UNTRAINED = os.getenv("AI_FILTER_UNTRAINED", "true").lower() == "true"

# ============ NEWS FILTERS | فیلتر خبرها ============
# ⛔ توقف سیگنال موقع خبرهای بزرگ (FOMC خودکار + خبرهای دستی)
NEWS_BLACKOUT_ENABLED = os.getenv("NEWS_BLACKOUT_ENABLED", "true").lower() == "true"
NEWS_BLACKOUT_BEFORE_MIN = int(os.getenv("NEWS_BLACKOUT_BEFORE_MIN", "30"))   # 30 دقیقه قبل خبر توقف
NEWS_BLACKOUT_AFTER_MIN = int(os.getenv("NEWS_BLACKOUT_AFTER_MIN", "60"))     # 60 دقیقه بعد خبر توقف
# خبرهای دستی: فرمت UTC جدا با کاما → مثال: 2026-07-29 18:00,2026-08-01 12:30
NEWS_MANUAL_EVENTS = os.getenv("NEWS_MANUAL_EVENTS", "")
# 📰 فیلتر احساسات خبری CryptoPanic (نیاز به API Key رایگان از cryptopanic.com)
NEWS_SENTIMENT_FILTER = os.getenv("NEWS_SENTIMENT_FILTER", "false").lower() == "true"
CRYPTOPANIC_API_KEY = os.getenv("CRYPTOPANIC_API_KEY", "")
NEWS_BLOCK_RATIO = float(os.getenv("NEWS_BLOCK_RATIO", "0.65"))   # اگر 65%+ خبرها برخلاف سیگنال بود، بلاک
NEWS_MIN_VOTES = int(os.getenv("NEWS_MIN_VOTES", "5"))            # حداقل تعداد خبر برای قضاوت
NEWS_CACHE_MINUTES = int(os.getenv("NEWS_CACHE_MINUTES", "15"))   # کش ۱۵ دقیقه‌ای
# 📊 فیچر ۳: تقویت AI Score با احساسات خبری (نیاز به CRYPTOPANIC_API_KEY)
NEWS_AI_SCORE = os.getenv("NEWS_AI_SCORE", "false").lower() == "true"
NEWS_AI_BOOST = float(os.getenv("NEWS_AI_BOOST", "0.05"))         # +5% اگر خبرها همجهت، -5% اگر برخلاف
# ⚠️ فیچر ۴: هشدار تلگرام قبل از خبرهای مهم
NEWS_ALERT_ENABLED = os.getenv("NEWS_ALERT_ENABLED", "true").lower() == "true"
NEWS_ALERT_BEFORE_MIN = int(os.getenv("NEWS_ALERT_BEFORE_MIN", "30"))  # 30 دقیقه قبل خبر هشدار

# ============ WEEKLY MOVE REPORT | گزارش هفتگی کوین‌های آماده حرکت ============
WEEKLY_REPORT_ENABLED = os.getenv("WEEKLY_REPORT_ENABLED", "true").lower() == "true"
WEEKLY_REPORT_DAY = int(os.getenv("WEEKLY_REPORT_DAY", "6"))      # 6=یکشنبه (پیش‌فرض) - گزارش قبل از شروع هفته معاملاتی
WEEKLY_REPORT_HOUR = int(os.getenv("WEEKLY_REPORT_HOUR", "6"))    # ساعت ارسال (UTC)
WEEKLY_TOP_N = int(os.getenv("WEEKLY_TOP_N", "10"))               # چند کوین در لیست باشه

# ============ TWO-TIER SMART SCANNER | اسکنر دولایه هوشمند ============
SCAN_FAST_TOP_N = int(os.getenv("SCAN_FAST_TOP_N", "60"))    # 60 کوین فعال (حجم بالا) = هر اسکن
SCAN_SLOW_EVERY = int(os.getenv("SCAN_SLOW_EVERY", "12"))    # بقیه هر 12 اسکن (≈ هر 1 دقیقه با اینتروال 5ثانیه)

# تقویم FOMC 2026 (ساعت ۱۸:۰۰ UTC = اعلان نرخ بهره)
FOMC_DATES_2026 = [
    "2026-01-28 18:00", "2026-03-18 17:00", "2026-04-29 18:00",
    "2026-06-17 18:00", "2026-07-29 18:00", "2026-09-16 18:00",
    "2026-10-28 18:00", "2026-12-09 19:00",
]
# تایم‌فریم‌های مجاز — اگر خالی باشد همه استفاده می‌شوند
ALLOWED_TIMEFRAMES_STR = os.getenv("ALLOWED_TIMEFRAMES", "")
if ALLOWED_TIMEFRAMES_STR:
    ALLOWED_TIMEFRAMES = [t.strip() for t in ALLOWED_TIMEFRAMES_STR.split(",") if t.strip()]
else:
    ALLOWED_TIMEFRAMES = TIMEFRAMES
# استراتژی‌های مجاز — اگر خالی باشد همه مجازند
ALLOWED_STRATEGIES_STR = os.getenv("ALLOWED_STRATEGIES", "")
ALLOWED_STRATEGIES = [s.strip() for s in ALLOWED_STRATEGIES_STR.split(",") if s.strip()] if ALLOWED_STRATEGIES_STR else []

# فیلتر RSI: سیگنال LONG فقط اگر RSI بالای این مقدار (0 = غیرفعال)
MIN_RSI_LONG = float(os.getenv("MIN_RSI_LONG", "0"))
# فیلتر RSI: سیگنال SHORT فقط اگر RSI پایین این مقدار (0 = غیرفعال)
MAX_RSI_SHORT = float(os.getenv("MAX_RSI_SHORT", "0"))
# 🎯 فیلتر عبور RSI (خرید: رد شدن از آستانه به بالا / فروش برعکس) — 0 = غیرفعال
RSI_LONG_CROSS = float(os.getenv("RSI_LONG_CROSS", "0"))    # خرید وقتی RSI از این رد شد به بالا
RSI_LONG_BREAK = float(os.getenv("RSI_LONG_BREAK", "0"))    # خرید وقتی RSI از این بالا شکست
RSI_SHORT_CROSS = float(os.getenv("RSI_SHORT_CROSS", "0"))  # فروش وقتی RSI از این رد شد به پایین
RSI_SHORT_BREAK = float(os.getenv("RSI_SHORT_BREAK", "0"))  # فروش وقتی RSI از این پایین شکست

# ==========================================================
# Strategy 2 (Candle Setup) - قابل تنظیم از .env
# ==========================================================
S2_SHADOW_BIG = float(os.getenv("S2_SHADOW_BIG", "2.0"))        # سایه حداقل چند برابر بدنه
S2_SHADOW_SMALL = float(os.getenv("S2_SHADOW_SMALL", "0.25"))   # سایه سمت دیگر حداکثر
S2_VOLUME_RATIO = float(os.getenv("S2_VOLUME_RATIO", "1.2"))    # حداقل ضریب حجم
S2_SR_FILTER = os.getenv("S2_SR_FILTER", "true").lower() == "true"  # فقط نزدیک حمایت/مقاومت
S2_SR_PROXIMITY_PCT = float(os.getenv("S2_SR_PROXIMITY_PCT", "1.5"))  # فاصله مجاز به S/R (٪)

# ==========================================================
# Strategy 3 (HH/LL Breakout) - قابل تنظیم از .env
# ==========================================================
S3_SMA7_FILTER = os.getenv("S3_SMA7_FILTER", "true").lower() == "true"  # شکست فقط در جهت SMA7
S3_VOLUME_RATIO = float(os.getenv("S3_VOLUME_RATIO", "1.5"))            # حداقل ضریب حجم شکست

# تعداد استراتژی‌هایی که باید همزمان تأیید کنند تا سیگنال ارسال شود (2 = قوی‌تر و دقیق‌تر)
VOTES_NEEDED = int(os.getenv("VOTES_NEEDED", "2"))  # legacy compatibility; scoring below is authoritative
# ============ SIGNAL SCORING / MARKET REGIME ============
MIN_SIGNAL_SCORE = float(os.getenv("MIN_SIGNAL_SCORE", "70"))
S1_SCORE = float(os.getenv("S1_SCORE", "30"))
S2_SCORE = float(os.getenv("S2_SCORE", "25"))
S3_SCORE = float(os.getenv("S3_SCORE", "30"))
MTF_4H_SCORE = float(os.getenv("MTF_4H_SCORE", "20"))
MTF_1H_SCORE = float(os.getenv("MTF_1H_SCORE", "15"))
MAX_BREAKOUT_EXTENSION_ATR = float(os.getenv("MAX_BREAKOUT_EXTENSION_ATR", "1.5"))
RANGE_ADX_THRESHOLD = float(os.getenv("RANGE_ADX_THRESHOLD", "18"))
S1_MIN_ADX = float(os.getenv("S1_MIN_ADX", "23"))
S1_MIN_VOLUME_RATIO = float(os.getenv("S1_MIN_VOLUME_RATIO", "1.05"))
S1_RSI_LONG = float(os.getenv("S1_RSI_LONG", "55"))
S1_RSI_SHORT = float(os.getenv("S1_RSI_SHORT", "45"))
S1_DI_CROSS_LOOKBACK = int(os.getenv("S1_DI_CROSS_LOOKBACK", "3"))
S3_MIN_BODY_RATIO = float(os.getenv("S3_MIN_BODY_RATIO", "0.55"))
S3_BREAKOUT_ATR_BUFFER = float(os.getenv("S3_BREAKOUT_ATR_BUFFER", "0.10"))
DUPLICATE_CANDLE_LOCK = os.getenv("DUPLICATE_CANDLE_LOCK", "true").lower() == "true"
# حداکثر فاصلهٔ قیمت لحظه‌ای از قیمت سیگنال (٪) — اگر قیمت جابه‌جا شده بود سیگنال ارسال نشود
MAX_SLIPPAGE = float(os.getenv("MAX_SLIPPAGE", "0.5"))

OB_MIN_BIDS = 5
OB_MIN_ASKS = 5
OB_MAX_SPREAD_PCT = 0.5
# آستانهٔ عدم تعادل اردربوک (قابل تنظیم از .env — برای دیتای Bitget باید بالاتر باشد)
OB_MIN_IMBALANCE_CONF = float(os.getenv("OB_MIN_IMBALANCE_CONF", "0.15"))

OB_QUALITY_MIN_SCORE = float(os.getenv("OB_QUALITY_MIN_SCORE", "0.45"))
OB_AUTO_FILTER_ENABLED = os.getenv("OB_AUTO_FILTER_ENABLED", "true").lower() == "true"
OB_MIN_DEPTH_USDT = float(os.getenv("OB_MIN_DEPTH_USDT", "50000"))
OB_MAX_STOP_HUNT_RISK = float(os.getenv("OB_MAX_STOP_HUNT_RISK", "0.6"))
OB_MAX_SLIPPAGE_PCT = float(os.getenv("OB_MAX_SLIPPAGE_PCT", "0.3"))
# حداکثر مجاز ریسک شکار استاپ در چک پایه validate_order_book (از .env قابل تنظیم)
OB_STOP_HUNT_MAX = float(os.getenv("OB_STOP_HUNT_MAX", "0.7"))

# 🧱 فیچر ۱: تشخیص دیوار (بزرگترین سفارش خرید/فروش)
OB_WALL_FILTER = os.getenv("OB_WALL_FILTER", "true").lower() == "true"
OB_WALL_MIN_MULT = float(os.getenv("OB_WALL_MIN_MULT", "5.0"))    # دیوار = 5 برابر سفارش متوسط
OB_WALL_BLOCK_PCT = float(os.getenv("OB_WALL_BLOCK_PCT", "0.5"))  # دیوار برخلاف در فاصله 0.5% → بلاک
# 📐 فیچر ۲: عدم تعادل سه‌لایه (تله: لایه نزدیک برخلاف لایه دور)
OB_BAND_TRAP_FILTER = os.getenv("OB_BAND_TRAP_FILTER", "true").lower() == "true"
# 📈 فیچر ۳: مومنتوم عدم تعادل (فشار پایدار خرید/فروش)
OB_MOMENTUM_FILTER = os.getenv("OB_MOMENTUM_FILTER", "true").lower() == "true"
OB_MOMENTUM_MIN = float(os.getenv("OB_MOMENTUM_MIN", "0.15"))     # آستانه فشار برخلاف
OB_MOMENTUM_SAMPLES = int(os.getenv("OB_MOMENTUM_SAMPLES", "3"))  # میانگین 3 قرائت اخیر
# 🎭 فیچر ۴: تشخیص دیوار فیک (اسپوفینگ - دیواری که ناگهان محو می‌شه)
OB_SPOOF_FILTER = os.getenv("OB_SPOOF_FILTER", "true").lower() == "true"

# ==========================================================
# SYMBOL FILTERING - فقط کریپتو و طلا
# ==========================================================
# نمادهای طلا که از CoinMarketCap گرفته می‌شوند
GOLD_SYMBOLS = ["PAXGUSDT", "XAUTUSDT"]
# سهم‌ها/کالاهای غیرکریپتو که نباید سیگنال بدهند (از .env قابل تنظیم — با کاما جدا)
NON_CRYPTO_SYMBOLS = {s.strip().upper() for s in os.getenv(
    "NON_CRYPTO_SYMBOLS",
    "SOXL,SOX,XAG,XAU,CL,BZ,SPCX,SKHYNIX,KORU,SLX,QQQ,SPY,TSLA,NVDA,AAPL,AMZN"
).split(",") if s.strip()}
# فقط این کوین‌ها سیگنال بدهند (خالی = همه) — نام کوین بدون USDT، با کاما جدا
ALLOWED_COINS = {s.strip().upper() for s in os.getenv("ALLOWED_COINS", "").split(",") if s.strip()}

# ==========================================================
# 1. Async Database
# ==========================================================
def _sync_execute(query: str, params: tuple = ()):
    if USE_TURSO and _turso_http_url:
        _, rows = _turso_execute(query, params)
        return rows
    with sqlite3.connect(DB_NAME) as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        conn.commit()
        return cursor.fetchall()

def _sync_fetch_df(query: str, params: tuple = ()) -> pd.DataFrame:
    if USE_TURSO and _turso_http_url:
        cols, rows = _turso_execute(query, params)
        return pd.DataFrame(rows, columns=cols)
    with sqlite3.connect(DB_NAME) as conn:
        return pd.read_sql_query(query, conn, params=params)

async def db_execute(query: str, params: tuple = ()):
    return await asyncio.to_thread(_sync_execute, query, params)

async def db_fetch_df(query: str, params: tuple = ()) -> pd.DataFrame:
    return await asyncio.to_thread(_sync_fetch_df, query, params)

async def record_feedback(alert_id, feedback, *, automatic=False):
    # The trigger updates the paired outcome in the same SQL statement.
    sql = "UPDATE signal_history SET feedback=?,resolved_at=CURRENT_TIMESTAMP WHERE alert_id=?"
    if automatic:
        sql += " AND feedback IS NULL"
    await db_execute(sql, (feedback, alert_id))
    rows = await db_execute("""
        SELECT h.feedback, f.outcome FROM signal_history h
        LEFT JOIN trade_features f ON f.alert_id=h.alert_id AND f.training_v1=1
        WHERE h.alert_id=?""", (alert_id,))
    if not rows or rows[0][0] != feedback:
        return False
    if rows[0][1] != int(feedback == "good"):
        LOGGER.warning("Feedback has no matched training row: %s", alert_id)
        return False
    return True


async def init_database():
    queries = [
        """CREATE TABLE IF NOT EXISTS trade_features (
            id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT,
            rsi REAL, spread_pct REAL, vol_ratio REAL, lower_wick_ratio REAL,
            upper_wick_ratio REAL, trend_code INTEGER, adx REAL,
            plus_di REAL, minus_di REAL, price_to_sma7_ratio REAL,
            atr_pct REAL, orderbook_imbalance REAL,
            outcome INTEGER DEFAULT NULL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""",
        """CREATE TABLE IF NOT EXISTS signal_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, alert_id TEXT UNIQUE,
            symbol TEXT, interval TEXT, direction TEXT, strategy TEXT,
            entry_price REAL, stop_loss REAL, tp1 REAL, tp2 REAL, tp3 REAL,
            sl_percent REAL, rsi REAL, adx REAL, trend TEXT, ai_prob REAL,
            ai_confidence TEXT, ob_imbalance REAL, ob_slippage REAL,
            ob_stop_hunt REAL, ob_iceberg_bids INTEGER, ob_iceberg_asks INTEGER,
            ob_quality_score REAL, ob_rejection_reason TEXT,
            feedback TEXT DEFAULT NULL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""",
        """CREATE TABLE IF NOT EXISTS bot_stats (
            key TEXT PRIMARY KEY, value INTEGER DEFAULT 0)""",
        """CREATE TABLE IF NOT EXISTS gemini_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT,
            pattern_detected TEXT, signal TEXT, confidence_score REAL,
            analysis_summary TEXT, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)"""
    ]
    for q in queries:
        await db_execute(q)
    # 🛠️ مهاجرت خودکار: اگر جدول‌های قدیمی ستون‌های جدید را ندارند، اضافه کن
    # (مثلاً جدول trade_features قدیمی ستون adx را نداشت و سیگنال ذخیره نمی‌شد)
    _migrations = {
        "trade_features": [
            "strategy_mask INTEGER", "btc4 TEXT", "tf1 TEXT", "tf4 TEXT",
            "rsi REAL", "spread_pct REAL", "vol_ratio REAL",
            "lower_wick_ratio REAL", "upper_wick_ratio REAL", "trend_code INTEGER",
            "adx REAL", "plus_di REAL", "minus_di REAL",
            "price_to_sma7_ratio REAL", "atr_pct REAL", "orderbook_imbalance REAL",
            "outcome INTEGER DEFAULT NULL", "alert_id TEXT", "training_v1 INTEGER NOT NULL DEFAULT 0",
        ],
        "signal_history": [
            "checked_ms INTEGER", "label_status TEXT", "resolved_at DATETIME",
            "interval TEXT", "direction TEXT", "strategy TEXT",
            "entry_price REAL", "stop_loss REAL", "tp1 REAL", "tp2 REAL", "tp3 REAL",
            "sl_percent REAL", "adx REAL", "ai_prob REAL", "ai_confidence TEXT",
            "ob_imbalance REAL", "ob_slippage REAL", "ob_stop_hunt REAL",
            "ob_iceberg_bids INTEGER", "ob_iceberg_asks INTEGER",
            "ob_quality_score REAL", "ob_rejection_reason TEXT", "feedback TEXT DEFAULT NULL",
        ],
    }
    for _t, _cols in _migrations.items():
        try:
            _existing = {_r[1] for _r in await db_execute("PRAGMA table_info({})".format(_t))}
        except Exception as _e:
            LOGGER.warning("Migration PRAGMA failed for {}: {}".format(_t, _e))
            continue
        for _col in _cols:
            _name = _col.split(" ")[0]
            if _name not in _existing:
                try:
                    await db_execute("ALTER TABLE {} ADD COLUMN {}".format(_t, _col))
                    LOGGER.info("Migrated: added column {} to {}".format(_name, _t))
                except Exception as _e:
                    LOGGER.error("Migration ALTER failed {} {}: {}".format(_t, _name, _e))
    await db_execute("CREATE UNIQUE INDEX IF NOT EXISTS features_by_alert ON trade_features(alert_id)")
    await db_execute("""
        CREATE TRIGGER IF NOT EXISTS link_signal_feedback_v1
        AFTER UPDATE OF feedback ON signal_history
        WHEN NEW.feedback IN ('good','bad')
        BEGIN
            UPDATE trade_features SET outcome = CASE NEW.feedback WHEN 'good' THEN 1 ELSE 0 END
            WHERE alert_id = NEW.alert_id;
        END""")
    # Explicit opt-in at insertion only. Never promote historical rows on restart.
    counts = await db_execute("""
        SELECT count(*), count(f.outcome) FROM trade_features f
        JOIN signal_history h ON h.alert_id=f.alert_id WHERE f.training_v1=1""")
    LOGGER.info("New signals only: %d recorded, %d labeled", *counts[0])
    for k in ["total_signals","feedback_good","feedback_bad","ob_rejected","spread_rejected",
              "ob_quality_rejected","ob_depth_rejected","ob_stop_hunt_rejected","ob_slippage_rejected","volume_rejected"]:
        await db_execute("INSERT OR IGNORE INTO bot_stats (key, value) VALUES (?, 0)", (k,))
    LOGGER.info("Database initialized.")

# ==========================================================
# 2. Rate Limiting
# ==========================================================
class RateLimiter:
    """Space starts across all endpoints of one exchange."""
    def __init__(self, rate=5, per=1):
        self.spacing = per / rate
        self.next_start = self.paused_until = 0.0
        self.lock = asyncio.Lock()

    async def acquire(self):
        async with self.lock:
            if time.monotonic() < self.paused_until:
                return False
            await asyncio.sleep(max(0, self.next_start - time.monotonic()))
            if time.monotonic() < self.paused_until:
                return False
            self.next_start = time.monotonic() + self.spacing
            return True

    def pause(self, seconds):
        self.paused_until = max(self.paused_until, time.monotonic() + seconds)


binance_limiter = RateLimiter(rate=2)
bybit_limiter = RateLimiter()
okx_limiter = RateLimiter()
bitget_limiter = RateLimiter()

# ==========================================================
# 3. Exchanges (Klines)
# ==========================================================
# Note: Exchanges with None URLs will be skipped
EXCHANGES = [
    {"name":"Binance","weight":10,"limiter":binance_limiter,
     "url": (BINANCE_FUTURES_KLINES_URL + "?symbol={symbol}&interval={interval}&limit=200") if BINANCE_FUTURES_KLINES_URL else None,
     "interval_map":{"15m":"15m","1h":"1h","4h":"4h","1d":"1d"},
     "parser": lambda d: d if isinstance(d, list) else None},
    {"name":"Bybit","weight":8,"limiter":bybit_limiter,
     "url": (BYBIT_KLINES_URL + "?category=linear&symbol={symbol}&interval={interval}&limit=200") if BYBIT_KLINES_URL else None,
     "interval_map":{"1m":"1","15m":"15","1h":"60","4h":"240","1d":"D"},
     "parser": lambda d: _parse_bybit(d)},
    {"name":"OKX","weight":8,"limiter":okx_limiter,
     "url": (OKX_KLINES_URL + "?instId={symbol}-SWAP&bar={interval}&limit=200") if OKX_KLINES_URL else None,
     "interval_map":{"15m":"15m","1h":"1H","4h":"4H","1d":"1D"},
     "parser": lambda d: _parse_okx(d)}
]

# Klines exchanges (skip ones without URL)
gate_limiter = RateLimiter(rate=2)
# Shared with order book requests on Bitget.
bitget_limiter.spacing = 0.5
_reserve_feeds = (
    {"name": "Bitget", "weight": 6, "limiter": bitget_limiter,
     "url": "https://api.bitget.com/api/v2/mix/market/candles?productType=USDT-FUTURES&symbol={symbol}&granularity={interval}&limit=200",
     "tickers": "https://api.bitget.com/api/v2/mix/market/tickers?productType=USDT-FUTURES",
     "interval_map": {"15m": "15m", "1h": "1H", "4h": "4H", "1d": "1Dutc"}},
    {"name": "Gate", "weight": 5, "limiter": gate_limiter,
     "url": "https://api.gateio.ws/api/v4/futures/usdt/candlesticks?contract={symbol}&interval={interval}&limit=200",
     "tickers": "https://api.gateio.ws/api/v4/futures/usdt/tickers",
     "interval_map": {}},
)
EXCHANGES.extend(_reserve_feeds)
_reserve_ready = set()


def _reserve_rows(name, data):
    if name == "Bitget":
        return data.get("data") or [] if data.get("code") == "00000" else []
    return data if isinstance(data, list) else []


def _reserve_candles(name, data, interval):
    import math
    rows = []
    for item in _reserve_rows(name, data):
        if name == "Gate":
            ts = int(item["t"]) * 1000
            values = [float(item[k]) for k in ("o", "h", "l", "c", "v")]
        else:
            ts = int(item[0])
            values = list(map(float, item[1:6]))
        o, h, low, c, volume = values
        if not all(map(math.isfinite, values)) or volume < 0 or not (0 < low <= min(o,c) <= max(o,c) <= h):
            return []
        rows.append([ts, *values])
    rows.sort()
    step = {"1m":60, "15m":900, "1h":3600, "4h":14400, "1d":86400}[interval] * 1000
    if not rows or rows[-1][0] != int(time.time()*1000) // step * step:
        return []
    if any(b[0]-a[0] != step for a,b in zip(rows, rows[1:])):
        return []
    return rows[-200:]


def _reserve_volumes(name, data):
    import math
    volumes = {}
    btc = 0
    for item in _reserve_rows(name, data):
        try:
            if name == "Gate":
                contract = item["contract"]
                if not contract.endswith("_USDT"):
                    continue
                symbol = contract[:-5] + "USDT"
                quote, price = float(item["volume_24h_quote"]), float(item["last"])
            else:
                symbol = item["symbol"]
                quote, price = float(item["usdtVolume"]), float(item["lastPr"])
            if not symbol.endswith("USDT") or not symbol.isalnum():
                continue
            if not (0 < price < math.inf and 0 < quote < math.inf):
                continue
            if symbol == "BTCUSDT":
                btc = price
            volumes[symbol] = quote
        except (ValueError, KeyError, TypeError):
            continue
    return {s:v for s,v in volumes.items() if btc and v >= btc * MIN_BTC_VOLUME}


async def _reserve_tickers(session):
    for ex in _reserve_feeds:
        if not await ex["limiter"].acquire():
            continue
        try:
            async with session.get(ex["tickers"], timeout=8) as r:
                if r.status in (418, 429):
                    await _exchange_pause(ex["limiter"], r)
                elif r.status == 200:
                    volumes = _reserve_volumes(ex["name"], await r.json())
                    if volumes:
                        LOGGER.info("Reserve ticker feed %s: %d symbols", ex["name"], len(volumes))
                        return volumes
                else:
                    ex["limiter"].pause(60)
        except Exception as exc:
            ex["limiter"].pause(60)
            LOGGER.warning("%s ticker unavailable: %s", ex["name"], type(exc).__name__)
    return {}


KLINES_EXCHANGES = [e for e in EXCHANGES if e.get("url")]

# Spot exchanges for GOLD symbols (PAXGUSDT, XAUTUSDT)
SPOT_EXCHANGES = [
    {"name":"Binance Spot","weight":10,"limiter":binance_limiter,
     "url": (BINANCE_SPOT_KLINES_URL + "?symbol={symbol}&interval={interval}&limit=200") if BINANCE_SPOT_KLINES_URL else None,
     "interval_map":{"15m":"15m","1h":"1h","4h":"4h","1d":"1d"},
     "parser": lambda d: d if isinstance(d, list) else None},
    {"name":"Bybit Spot","weight":8,"limiter":bybit_limiter,
     "url": (BYBIT_KLINES_URL + "?category=spot&symbol={symbol}&interval={interval}&limit=200") if BYBIT_KLINES_URL else None,
     "interval_map":{"1m":"1","15m":"15","1h":"60","4h":"240","1d":"D"},
     "parser": lambda d: _parse_bybit(d)},
]
SPOT_EXCHANGES = [e for e in SPOT_EXCHANGES if e.get("url")]

def _parse_bybit(data):
    try:
        if data.get("retCode") != 0: return None
        res = data.get("result", {}).get("list", [])
        return [[int(x[0]), x[1], x[2], x[3], x[4], x[5]] for x in reversed(res)]
    except: return None

def _parse_okx(data):
    try:
        res = data.get("data", [])
        return [[int(x[0]), x[1], x[2], x[3], x[4], x[5]] for x in reversed(res)]
    except: return None

def validate_klines(klines, symbol):
    if not klines or len(klines) < 10:
        return False, "too_few"
    try:
        last = float(klines[-1][4])
        prev = float(klines[-2][4])
    except: return False, "format"
    if prev > 0 and abs(last - prev) / prev > 0.5:
        return False, "jump"
    if last <= 0 or last > 1e6 or last < 1e-6:
        return False, "range"
    return True, "ok"

def weekly_move_score(klines):
    """Score how likely a coin is to make a big move this week.
    Combines: volatility (ATR%), range squeeze (tight range = explosion coming), volume surge."""
    try:
        H = [float(k[2]) for k in klines[:-1]]
        L = [float(k[3]) for k in klines[:-1]]
        C = [float(k[4]) for k in klines[:-1]]
        V = [float(k[5]) for k in klines[:-1]]
        if len(C) < 25:
            return None
        cc = C[-1]
        # 1) Volatility: ATR% (higher = moves more)
        atr = calc_atr(H, L, C, 14)
        atr_pct = (atr / cc) * 100 if cc > 0 else 0
        # 2) Squeeze: last 7 candles range vs previous 30 (tight range before big move)
        r7 = (max(H[-7:]) - min(L[-7:])) / cc * 100
        r30 = (max(H[-30:]) - min(L[-30:])) / cc * 100 if len(C) >= 30 else r7
        squeeze = 1.0 - min(1.0, r7 / r30) if r30 > 0 else 0   # 1 = very tight = ready to explode
        # 3) Volume surge: last 3 vs average 20
        avg_v = sum(V[-20:]) / 20
        vol_ratio = (sum(V[-3:]) / 3) / avg_v if avg_v > 0 else 1.0
        vol_score = min(1.0, (vol_ratio - 1.0))                 # >1 means volume growing
        # 4) Breakout proximity: price near 30d high/low = about to break
        hi30 = max(H[-30:]) if len(H) >= 30 else max(H)
        lo30 = min(L[-30:]) if len(L) >= 30 else min(L)
        rng = (hi30 - lo30) / cc * 100 if cc > 0 else 0
        breakout = 0.0
        if rng > 0:
            dist_hi = (hi30 - cc) / cc * 100
            dist_lo = (cc - lo30) / cc * 100
            near_edge = min(dist_hi, dist_lo)
            breakout = max(0.0, 1.0 - near_edge / (rng * 0.2))  # near edge of range
        score = (atr_pct / 8.0) * 0.30 + squeeze * 0.30 + max(0, vol_score) * 0.20 + breakout * 0.20
        score = min(1.0, max(0.0, score))
        reasons = []
        if squeeze >= 0.5: reasons.append("Squeeze | فشردگی رنج")
        if atr_pct >= 4: reasons.append("High volatility | نوسان بالا")
        if vol_ratio >= 1.3: reasons.append("Volume surge | جهش حجم")
        if breakout >= 0.6: reasons.append("Near breakout | نزدیک شکست")
        # 5) جهت احتمالی حرکت: EMA20 روزانه + تغییر ۷ روزه
        ema20 = sum(C[-20:]) / 20 if len(C) >= 20 else sum(C) / len(C)
        ch7 = (cc / C[-8] - 1) * 100 if len(C) >= 8 else 0.0
        up_votes = 0
        down_votes = 0
        if cc > ema20: up_votes += 1
        else: down_votes += 1
        if ch7 > 0: up_votes += 1
        elif ch7 < 0: down_votes += 1
        # حجم در جهت: اگر حجم رشد کرده و قیمت بالا/پایین رفته
        if vol_ratio >= 1.2:
            if ch7 > 0: up_votes += 1
            elif ch7 < 0: down_votes += 1
        if up_votes > down_votes: direction = "UP"
        elif down_votes > up_votes: direction = "DOWN"
        else: direction = "NEUTRAL"
        return {"score": score, "atr_pct": atr_pct, "squeeze": squeeze,
                "vol_ratio": vol_ratio, "breakout": breakout, "price": cc, "reasons": reasons,
                "direction": direction, "ch7": ch7}
    except Exception:
        return None

def _market_symbol(ex, symbol):
    if ex["name"] == "Gate" and symbol.endswith("USDT"):
        return symbol[:-4] + "_USDT"
    if ex["name"] == "OKX" and symbol.endswith("USDT"):
        return symbol[:-4] + "-USDT"
    return symbol


async def fetch_klines(session, symbol, interval):
    # اگر نماد طلا باشد، از Spot exchanges استفاده کن
    if symbol in GOLD_SYMBOLS:
        exchanges_to_try = SPOT_EXCHANGES
        LOGGER.info("Using Spot API for {}".format(symbol))
    else:
        exchanges_to_try = KLINES_EXCHANGES

    for ex in sorted(exchanges_to_try, key=lambda x: ("Binance" in x["name"], -x["weight"])):
        try:
            if "tickers" in ex and not symbol.endswith("USDT"):
                continue
            if not await ex["limiter"].acquire():
                continue
            mi = ex["interval_map"].get(interval, interval)
            url = ex["url"].format(symbol=_market_symbol(ex, symbol), interval=mi)
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=8)) as r:
                if r.status == 200:
                    data = await r.json()
                    if "tickers" in ex:
                        if isinstance(data, dict) and str(data.get("code")) == "429":
                            ex["limiter"].pause(60)
                            continue
                        klines = _reserve_candles(ex["name"], data, interval)
                    else:
                        klines = ex["parser"](data)
                    if klines and len(klines) >= 50:
                        ok, _ = validate_klines(klines, symbol)
                        if ok:
                            if "tickers" in ex and ex["name"] not in _reserve_ready:
                                _reserve_ready.add(ex["name"])
                                LOGGER.info("Validated reserve candles from %s", ex["name"])
                            return klines
                elif r.status in (418, 429):
                    await _exchange_pause(ex["limiter"], r)
                elif "tickers" in ex and (r.status >= 500 or r.status in (403, 451)):
                    ex["limiter"].pause(300)
        except Exception as exc:
            if "tickers" in ex and isinstance(exc, (asyncio.TimeoutError, aiohttp.ClientError)):
                ex["limiter"].pause(60)
            LOGGER.debug("Candle fetch failed %s %s", ex["name"], type(exc).__name__)
        await asyncio.sleep(0.05)
    return None

# ==========================================================
# 3b. Multi-Exchange Order Book
# ==========================================================
# Note: Exchanges with None URLs are skipped automatically (no crash)
def _ob_url(base, suffix):
    """Build order book URL; returns None if base URL is not set in .env"""
    return (base + suffix) if base else None

EXCHANGES = [
    {
        "name": "Binance Futures",
        "limiter": binance_limiter,
        "url": _ob_url(BINANCE_FUTURES_DEPTH_URL, "?symbol={symbol}&limit={limit}"),
        "parser": lambda d: (d.get("bids", []), d.get("asks", []))
    },
    {
        "name": "Binance Spot",
        "limiter": binance_limiter,
        "url": _ob_url(BINANCE_SPOT_DEPTH_URL, "?symbol={symbol}&limit={limit}"),
        "parser": lambda d: (d.get("bids", []), d.get("asks", []))
    },
    {
        "name": "Bybit Linear",
        "limiter": bybit_limiter,
        "url": _ob_url(BYBIT_DEPTH_URL, "?category=linear&symbol={symbol}&limit={limit}"),
        "parser": lambda d: _parse_bybit_ob(d)
    },
    {
        "name": "Bybit Spot",
        "limiter": bybit_limiter,
        "url": _ob_url(BYBIT_DEPTH_URL, "?category=spot&symbol={symbol}&limit={limit}"),
        "parser": lambda d: _parse_bybit_ob(d)
    },
    {
        "name": "OKX",
        "limiter": okx_limiter,
        "url": _ob_url(OKX_DEPTH_URL, "?instId={symbol}-SWAP&sz={limit}"),
        "parser": lambda d: _parse_okx_ob(d)
    },
    {
        "name": "Bitget Futures",
        "limiter": bitget_limiter,
        "url": _ob_url(BITGET_FUTURES_DEPTH_URL, "?symbol={symbol}&limit={limit}&productType=USDT-FUTURES"),
        "parser": lambda d: _parse_bitget_ob(d)
    },
    {
        "name": "Bitget Spot",
        "limiter": bitget_limiter,
        "url": _ob_url(BITGET_SPOT_DEPTH_URL, "?symbol={symbol}&limit={limit}&type=step0"),
        "parser": lambda d: _parse_bitget_spot_ob(d)
    }
]

# Skip exchanges without URL - never crash because of missing .env URLs
EXCHANGES = [e for e in EXCHANGES if e["url"]]
# Futures OB exchanges (crypto) and Spot OB exchanges (gold)
OB_EXCHANGES = [e for e in EXCHANGES if "Spot" not in e["name"]]
SPOT_OB_EXCHANGES = [e for e in EXCHANGES if "Spot" in e["name"]]
LOGGER.info("Order book exchanges active: {}".format(", ".join(e["name"] for e in EXCHANGES)))

BINANCE_BAN_SECONDS = int(os.getenv("BINANCE_BAN_SECONDS", "300"))


async def _exchange_pause(limiter, response):
    import re
    from email.utils import parsedate_to_datetime
    value = response.headers.get("Retry-After", "").strip()
    delay = 3600 if response.status == 418 else 60
    if limiter is binance_limiter:
        delay = max(delay, BINANCE_BAN_SECONDS)
    if value.isdecimal():
        delay = max(delay, int(value))
    elif value:
        try:
            delay = max(delay, parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            pass
    limiter.pause(delay + 2)
    if limiter is binance_limiter:
        try:
            match = re.search(r"banned until\s+(\d{10,13})\b", await response.text(), re.I)
            if match:
                until = int(match[1])
                delay = max(delay, (until / 1000 if until > 10**11 else until) - time.time())
                limiter.pause(delay + 2)
        except Exception:
            pass
        await db_execute("INSERT INTO bot_stats(key,value) VALUES ('binance_resume',?) "
                         "ON CONFLICT(key) DO UPDATE SET value=max(value,excluded.value)",
                         (int(time.time() + delay + 3),))
    LOGGER.warning("Exchange %s HTTP %s, paused for %.0fs", response.url.host, response.status, delay + 2)




def _parse_bybit_ob(data):
    try:
        if data.get("retCode") != 0: return [], []
        result = data.get("result", {})
        bids = [[b[0], b[1]] for b in result.get("b", [])]
        asks = [[a[0], a[1]] for a in result.get("a", [])]
        return bids, asks
    except: return [], []

def _parse_okx_ob(data):
    try:
        book = data.get("data", [{}])[0]
        bids = [[b[0], b[1]] for b in book.get("bids", [])]
        asks = [[a[0], a[1]] for a in book.get("asks", [])]
        return bids, asks
    except: return [], []

def _parse_bitget_ob(data):
    try:
        if data.get("code") != "00000": return [], []
        result = data.get("data", {})
        bids = [[b[0], b[1]] for b in result.get("bids", [])]
        asks = [[a[0], a[1]] for a in result.get("asks", [])]
        return bids, asks
    except: return [], []

def _parse_bitget_spot_ob(data):
    try:
        if data.get("code") != "00000": return [], []
        result = data.get("data", {})
        bids = [[b[0], b[1]] for b in result.get("bids", [])]
        asks = [[a[0], a[1]] for a in result.get("asks", [])]
        return bids, asks
    except: return [], []

async def fetch_order_book(session, symbol, limit=50):
    # اگر نماد طلا باشد، از Spot OB استفاده کن
    if symbol in GOLD_SYMBOLS:
        ob_to_try = SPOT_OB_EXCHANGES
        LOGGER.info("Using Spot OB for {}".format(symbol))
    else:
        ob_to_try = OB_EXCHANGES

    for ex in sorted(ob_to_try, key=lambda x: "Binance" in x["name"]):
        for attempt in range(2):
            try:
                if not await ex["limiter"].acquire():
                    break
                url = ex["url"].format(symbol=_market_symbol(ex, symbol), limit=limit)
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as r:
                    if r.status == 200:
                        data = await r.json()
                        bids, asks = ex["parser"](data)
                        if len(bids) >= OB_MIN_BIDS and len(asks) >= OB_MIN_ASKS:
                            LOGGER.info("OB from {} for {}: bids={}, asks={}".format(ex['name'], symbol, len(bids), len(asks)))
                            return bids, asks, ex["name"]
                        else:
                            LOGGER.warning("{} OB shallow for {}: bids={}, asks={}".format(ex['name'], symbol, len(bids), len(asks)))
                    elif r.status in (418, 429):
                        await _exchange_pause(ex["limiter"], r)
                        break
                    else:
                        LOGGER.warning("{} OB HTTP {} for {}".format(ex['name'], r.status, symbol))
            except Exception as e:
                LOGGER.warning("{} OB error {} (attempt {}): {}".format(ex['name'], symbol, attempt+1, e))
            await asyncio.sleep(0.3)
    LOGGER.error("All OB sources failed for {}".format(symbol))
    return [], [], None

# ==========================================================
# 4. Order Book Quality Validator
# ==========================================================
def validate_order_book(ob_data: dict, direction: str, symbol: str) -> Tuple[bool, str]:
    if ob_data["spread_pct"] > OB_MAX_SPREAD_PCT:
        return False, "spread_too_high ({:.3f}%)".format(ob_data['spread_pct'])
    imbalance = ob_data["imbalance"]
    if direction == "LONG" and imbalance < -OB_MIN_IMBALANCE_CONF:
        return False, "ob_against_long (imbalance: {:.2f})".format(imbalance)
    if direction == "SHORT" and imbalance > OB_MIN_IMBALANCE_CONF:
        return False, "ob_against_short (imbalance: {:.2f})".format(imbalance)
    if ob_data["stop_hunt_risk"] > OB_STOP_HUNT_MAX:
        return False, "stop_hunt_risk_high ({})".format(ob_data['stop_hunt_risk'])
    return True, "ok"

def ob_confidence_score(ob_data: dict, direction: str) -> float:
    score = 0.5
    imbalance = ob_data["imbalance"]
    if direction == "LONG":
        if imbalance > 0.3: score += 0.3
        elif imbalance > 0.1: score += 0.15
        elif imbalance < -0.3: score -= 0.3
    else:
        if imbalance < -0.3: score += 0.3
        elif imbalance < -0.1: score += 0.15
        elif imbalance > 0.3: score -= 0.3
    if ob_data["spread_pct"] < 0.05: score += 0.1
    elif ob_data["spread_pct"] > 0.3: score -= 0.2
    total_iceberg = ob_data["iceberg_bids"] + ob_data["iceberg_asks"]
    if total_iceberg >= 5: score += 0.1
    if ob_data["stop_hunt_risk"] > 0.5: score -= 0.2
    return max(0.0, min(1.0, score))

def ob_quality_filter(ob_data: dict, direction: str, symbol: str, entry_price: float = 0.0) -> Tuple[bool, str, float]:
    if not OB_AUTO_FILTER_ENABLED:
        return True, "auto_filter_disabled", ob_confidence_score(ob_data, direction)

    score = ob_confidence_score(ob_data, direction)
    reasons = []

    if score < OB_QUALITY_MIN_SCORE:
        reasons.append("quality_score_low ({:.2f} < {})".format(score, OB_QUALITY_MIN_SCORE))

    min_depth = OB_MIN_DEPTH_USDT
    if entry_price > 0:
        bid_depth_usdt = ob_data.get("bid_depth", 0) * entry_price
        ask_depth_usdt = ob_data.get("ask_depth", 0) * entry_price
    else:
        bid_depth_usdt = ob_data.get("bid_depth", 0)
        ask_depth_usdt = ob_data.get("ask_depth", 0)

    if direction == "LONG" and bid_depth_usdt < min_depth:
        reasons.append("bid_depth_low ({:,.0f} < {:,.0f} USDT)".format(bid_depth_usdt, min_depth))
    if direction == "SHORT" and ask_depth_usdt < min_depth:
        reasons.append("ask_depth_low ({:,.0f} < {:,.0f} USDT)".format(ask_depth_usdt, min_depth))

    if ob_data.get("stop_hunt_risk", 0) > OB_MAX_STOP_HUNT_RISK:
        reasons.append("stop_hunt_risk ({:.2f} > {})".format(ob_data['stop_hunt_risk'], OB_MAX_STOP_HUNT_RISK))

    if ob_data.get("slippage", 0) > OB_MAX_SLIPPAGE_PCT:
        reasons.append("slippage_high ({:.3f}% > {}%)".format(ob_data['slippage'], OB_MAX_SLIPPAGE_PCT))

    if ob_data["spread_pct"] > 0.3:
        reasons.append("spread_wide ({:.3f}% > 0.3%)".format(ob_data['spread_pct']))

    if reasons:
        return False, " | ".join(reasons), score
    return True, "quality_passed", score

# ==========================================================
# 5. Indicators
# ==========================================================
def calc_rsi(closes, period=14):
    if len(closes) < period + 1: return 50.0
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i-1]
        gains.append(d if d > 0 else 0.0)
        losses.append(abs(d) if d < 0 else 0.0)
    ag = sum(gains[:period]) / period
    al = sum(losses[:period]) / period
    alpha = 1.0 / period
    for i in range(period, len(gains)):
        ag = alpha * gains[i] + (1 - alpha) * ag
        al = alpha * losses[i] + (1 - alpha) * al
    if al == 0: return 100.0
    return round(100.0 - (100.0 / (1.0 + ag / al)), 2)

def calc_atr(highs, lows, closes, period=14):
    if len(highs) < period + 1: return 0.0
    trs = []
    for i in range(1, len(highs)):
        trs.append(max(highs[i]-lows[i], abs(highs[i]-closes[i-1]), abs(lows[i]-closes[i-1])))
    atr = sum(trs[:period]) / period
    for i in range(period, len(trs)):
        atr = (atr * (period - 1) + trs[i]) / period
    return atr

def calc_dmi(highs, lows, closes, period=14):
    if len(highs) < period * 2: return 0.0, 0.0, 0.0
    trs, pdm, mdm = [], [], []
    for i in range(1, len(highs)):
        tr = max(highs[i]-lows[i], abs(highs[i]-closes[i-1]), abs(lows[i]-closes[i-1]))
        up = highs[i] - highs[i-1]
        dn = lows[i-1] - lows[i]
        pdm.append(up if up > dn and up > 0 else 0.0)
        mdm.append(dn if dn > up and dn > 0 else 0.0)
        trs.append(tr)
    str_ = sum(trs[:period]); spdm = sum(pdm[:period]); smdm = sum(mdm[:period])
    dxs = []
    for i in range(period, len(trs)):
        str_ = str_ - str_/period + trs[i]
        spdm = spdm - spdm/period + pdm[i]
        smdm = smdm - smdm/period + mdm[i]
        pdi = (spdm / str_ * 100) if str_ > 0 else 0
        mdi = (smdm / str_ * 100) if str_ > 0 else 0
        s = pdi + mdi
        dx = (abs(pdi - mdi) / s * 100) if s > 0 else 0
        dxs.append((pdi, mdi, dx))
    if not dxs: return 0.0, 0.0, 0.0
    lp, lm, _ = dxs[-1]
    adx = sum(x[2] for x in dxs[:period]) / period if len(dxs) >= period else sum(x[2] for x in dxs) / len(dxs)
    for i in range(period, len(dxs)):
        adx = (adx * (period - 1) + dxs[i][2]) / period
    return round(lp, 2), round(lm, 2), round(adx, 2)

def find_pivots(highs, lows, lr=3):
    ph, pl = [], []
    for i in range(lr, len(highs) - lr - 1):
        if all(highs[i] > highs[i-j] for j in range(1, lr+1)) and all(highs[i] >= highs[i+j] for j in range(1, lr+1)):
            ph.append((i, highs[i]))
        if all(lows[i] < lows[i-j] for j in range(1, lr+1)) and all(lows[i] <= lows[i+j] for j in range(1, lr+1)):
            pl.append((i, lows[i]))
    return ph, pl

def dow_trend(ph, pl):
    if len(ph) < 2 or len(pl) < 2: return "NEUTRAL"
    if ph[-1][1] > ph[-2][1] and pl[-1][1] > pl[-2][1]: return "BULLISH"
    if ph[-1][1] < ph[-2][1] and pl[-1][1] < pl[-2][1]: return "BEARISH"
    return "NEUTRAL"

def htf_sr(k4h, k1d):
    s, r = [], []
    for klines in [k4h, k1d]:
        if klines and len(klines) >= 30:
            h = [float(k[2]) for k in klines[:-1]]
            l = [float(k[3]) for k in klines[:-1]]
            ph, pl = find_pivots(h, l)
            r.extend([p[1] for p in ph[-3:]])
            s.extend([p[1] for p in pl[-3:]])
    return s, r


# ==========================================================
# 5b. Multi-Timeframe Analysis (4H + 1H + 15M Confluence)
# ==========================================================
def analyze_4h_direction(k4h):
    """Analyze 4H timeframe for overall direction and key levels"""
    if not k4h or len(k4h) < 50:
        return "NEUTRAL", [], []

    H = [float(k[2]) for k in k4h[:-1]]
    L = [float(k[3]) for k in k4h[:-1]]
    C = [float(k[4]) for k in k4h[:-1]]

    ph, pl = find_pivots(H, L)
    trend = dow_trend(ph, pl)

    # Key levels from 4H
    key_levels = []
    if ph:
        key_levels.extend([p[1] for p in ph[-5:]])
    if pl:
        key_levels.extend([p[1] for p in pl[-5:]])

    # Simple OB detection (last 3 candles before strong move)
    ob_zones = []
    for i in range(len(k4h) - 10, len(k4h) - 3):
        if i < 3: continue
        o, h, l, c = float(k4h[i][1]), float(k4h[i][2]), float(k4h[i][3]), float(k4h[i][4])
        # Bullish OB: bearish candle before strong green move
        if c < o and float(k4h[i+1][4]) > float(k4h[i+1][1]) * 1.01:
            ob_zones.append((l, o, "bullish"))
        # Bearish OB: bullish candle before strong red move
        if c > o and float(k4h[i+1][4]) < float(k4h[i+1][1]) * 0.99:
            ob_zones.append((o, h, "bearish"))

    return trend, key_levels, ob_zones


def analyze_1h_structure(k1h):
    """Analyze 1H timeframe for trend, breaks, reversal, OB, FVG, Liquidity"""
    if not k1h or len(k1h) < 50:
        return "NEUTRAL", [], [], [], []

    H = [float(k[2]) for k in k1h[:-1]]
    L = [float(k[3]) for k in k1h[:-1]]
    C = [float(k[4]) for k in k1h[:-1]]
    O = [float(k[1]) for k in k1h[:-1]]

    ph, pl = find_pivots(H, L)
    trend = dow_trend(ph, pl)

    # Breaks (recent highs/lows broken)
    breaks = []
    if len(H) >= 10:
        recent_high = max(H[-10:])
        recent_low = min(L[-10:])
        if C[-1] > recent_high:
            breaks.append(("high", recent_high))
        if C[-1] < recent_low:
            breaks.append(("low", recent_low))

    # FVG (Fair Value Gaps) - 3 candle pattern
    fvg_zones = []
    for i in range(len(k1h) - 20, len(k1h) - 2):
        if i < 2: continue
        c1, h1, l1 = float(k1h[i-2][4]), float(k1h[i-2][2]), float(k1h[i-2][3])
        c2, h2, l2 = float(k1h[i-1][4]), float(k1h[i-1][2]), float(k1h[i-1][3])
        c3, h3, l3 = float(k1h[i][4]), float(k1h[i][2]), float(k1h[i][3])

        # Bullish FVG: candle 2 low > candle 1 high
        if l2 > h1:
            fvg_zones.append((h1, l2, "bullish"))
        # Bearish FVG: candle 2 high < candle 1 low
        if h2 < l1:
            fvg_zones.append((h2, l1, "bearish"))

    # Liquidity (Equal Highs/Lows)
    liquidity = []
    for i in range(len(H) - 15, len(H) - 1):
        for j in range(i + 1, len(H)):
            if abs(H[i] - H[j]) / H[i] < 0.001:  # 0.1% tolerance
                liquidity.append(("eq_high", H[i]))
            if abs(L[i] - L[j]) / L[i] < 0.001:
                liquidity.append(("eq_low", L[i]))

    # OB zones on 1H
    ob_zones = []
    for i in range(len(k1h) - 15, len(k1h) - 3):
        if i < 3: continue
        o, h, l, c = float(k1h[i][1]), float(k1h[i][2]), float(k1h[i][3]), float(k1h[i][4])
        if c < o and float(k1h[i+1][4]) > float(k1h[i+1][1]) * 1.015:
            ob_zones.append((l, o, "bullish"))
        if c > o and float(k1h[i+1][4]) < float(k1h[i+1][1]) * 0.985:
            ob_zones.append((o, h, "bearish"))

    return trend, breaks, fvg_zones, liquidity, ob_zones


def check_mtf_confluence(direction, h4_trend, h1_trend, h1_ob, h1_fvg, h1_liq, current_price):
    """Check if 15m signal aligns with 4H and 1H"""
    score_adjustment = 0.0
    reasons = []

    # 4H Direction check
    if h4_trend == "BULLISH" and direction == "LONG":
        score_adjustment += 0.10
        reasons.append("4H_Bullish_Align")
    elif h4_trend == "BEARISH" and direction == "SHORT":
        score_adjustment += 0.10
        reasons.append("4H_Bearish_Align")
    elif h4_trend != "NEUTRAL":
        score_adjustment -= 0.10
        reasons.append("4H_Misaligned")

    # 1H Trend check
    if h1_trend == "BULLISH" and direction == "LONG":
        score_adjustment += 0.10
        reasons.append("1H_Bullish_Align")
    elif h1_trend == "BEARISH" and direction == "SHORT":
        score_adjustment += 0.10
        reasons.append("1H_Bearish_Align")
    elif h1_trend != "NEUTRAL":
        score_adjustment -= 0.10
        reasons.append("1H_Misaligned")

    # 1H OB proximity check
    for ob_low, ob_high, ob_type in h1_ob:
        if ob_low * 0.995 <= current_price <= ob_high * 1.005:
            if ob_type == "bullish" and direction == "LONG":
                score_adjustment += 0.05
                reasons.append("1H_OB_Bullish_Proximity")
            elif ob_type == "bearish" and direction == "SHORT":
                score_adjustment += 0.05
                reasons.append("1H_OB_Bearish_Proximity")

    # 1H FVG proximity check
    for fvg_low, fvg_high, fvg_type in h1_fvg:
        if fvg_low * 0.995 <= current_price <= fvg_high * 1.005:
            if fvg_type == "bullish" and direction == "LONG":
                score_adjustment += 0.05
                reasons.append("1H_FVG_Bullish_Proximity")
            elif fvg_type == "bearish" and direction == "SHORT":
                score_adjustment += 0.05
                reasons.append("1H_FVG_Bearish_Proximity")

    # Liquidity sweep check
    for liq_type, liq_price in h1_liq:
        if abs(current_price - liq_price) / liq_price < 0.005:
            if liq_type == "eq_low" and direction == "LONG":
                score_adjustment += 0.05
                reasons.append("1H_Liq_Low_Sweep")
            elif liq_type == "eq_high" and direction == "SHORT":
                score_adjustment += 0.05
                reasons.append("1H_Liq_High_Sweep")

    return score_adjustment, reasons


# ==========================================================
# 6. Order Book Microstructure Analyzer
# ==========================================================
class OrderBookAnalyzer:
    @staticmethod
    def analyze(bids, asks, entry_price=0.0, sl_price=0.0):
        if not bids or not asks:
            return {"imbalance": 0.0, "imb5": 0.0, "imb20": 0.0,
                    "bid_wall": {"price": 0.0, "size": 0.0, "mult": 0.0, "dist_pct": 99.0},
                    "ask_wall": {"price": 0.0, "size": 0.0, "mult": 0.0, "dist_pct": 99.0},
                    "spread_pct": 0.0, "slippage": 0.0,
                    "stop_hunt_risk": 0.0, "iceberg_bids": 0, "iceberg_asks": 0,
                    "bid_depth": 0.0, "ask_depth": 0.0, "source": "none"}
        bv20 = sum(float(b[1]) for b in bids[:20])
        av20 = sum(float(a[1]) for a in asks[:20])
        bv10 = sum(float(b[1]) for b in bids[:10])
        av10 = sum(float(a[1]) for a in asks[:10])
        tv10 = bv10 + av10 + 1e-9
        imbalance = (bv10 - av10) / tv10
        bb = float(bids[0][0])
        ba = float(asks[0][0])
        spread_pct = ((ba - bb) / bb) * 100 if bb > 0 else 0.0
        slippage = spread_pct
        avg_bid_size = bv10 / 10 if bids else 0
        avg_ask_size = av10 / 10 if asks else 0
        iceberg_bids = sum(1 for b in bids[:20] if float(b[1]) > avg_bid_size * 3)
        iceberg_asks = sum(1 for a in asks[:20] if float(a[1]) > avg_ask_size * 3)
        stop_hunt_risk = 0.0
        if sl_price > 0 and entry_price > 0:
            bid_prices = [float(b[0]) for b in bids[:20]]
            ask_prices = [float(a[0]) for a in asks[:20]]
            all_prices = bid_prices + ask_prices
            sl_distances = [abs(p - sl_price) / sl_price * 100 for p in all_prices if p > 0]
            if sl_distances:
                min_dist = min(sl_distances)
                if min_dist < 0.1:
                    stop_hunt_risk = round(1.0 - (min_dist / 0.1), 2)

        # 📐 Multi-band imbalance: near(5) / mid(10) / far(20) - trap detection
        bv5 = sum(float(b[1]) for b in bids[:5])
        av5 = sum(float(a[1]) for a in asks[:5])
        imb5 = (bv5 - av5) / (bv5 + av5 + 1e-9)
        imb20 = (bv20 - av20) / (bv20 + av20 + 1e-9)

        # 🧱 Wall detection: biggest order within ±2% of mid price
        mid = (bb + ba) / 2 if bb > 0 and ba > 0 else 0
        bid_wall = {"price": 0.0, "size": 0.0, "mult": 0.0, "dist_pct": 99.0}
        ask_wall = {"price": 0.0, "size": 0.0, "mult": 0.0, "dist_pct": 99.0}
        if mid > 0:
            for b in bids[:50]:
                p, s = float(b[0]), float(b[1])
                d = (mid - p) / mid * 100
                if 0 <= d <= 2.0 and avg_bid_size > 0 and (s / avg_bid_size) > bid_wall["mult"]:
                    bid_wall = {"price": p, "size": s, "mult": round(s / avg_bid_size, 1), "dist_pct": round(d, 3)}
            for a in asks[:50]:
                p, s = float(a[0]), float(a[1])
                d = (p - mid) / mid * 100
                if 0 <= d <= 2.0 and avg_ask_size > 0 and (s / avg_ask_size) > ask_wall["mult"]:
                    ask_wall = {"price": p, "size": s, "mult": round(s / avg_ask_size, 1), "dist_pct": round(d, 3)}

        return {
            "imbalance": round(float(imbalance), 4),
            "imb5": round(float(imb5), 4),
            "imb20": round(float(imb20), 4),
            "bid_wall": bid_wall,
            "ask_wall": ask_wall,
            "spread_pct": round(float(spread_pct), 4),
            "slippage": round(float(slippage), 4),
            "stop_hunt_risk": round(float(stop_hunt_risk), 2),
            "iceberg_bids": int(iceberg_bids),
            "iceberg_asks": int(iceberg_asks),
            "bid_depth": round(float(bv20), 2),
            "ask_depth": round(float(av20), 2),
            "source": "multi"
        }

# ==========================================================
# 7. AI Engine
# ==========================================================
class ChartGenerator:
    @staticmethod
    def generate_chart_image(df: pd.DataFrame, symbol: str, signal: dict) -> bytes:
        fig, ax = plt.subplots(figsize=(10, 5), dpi=100)
        ax.plot(df.index, df["close"], label="Price", color="#1f77b4", linewidth=1.5)
        book = signal.get("book")
        if book and len(df)>1:
            span = min(len(df)-1, book["length"]-1)
            ax.plot([df.index[-span-1], df.index[-1]],
                    [book["line"]-span*book["slope"], book["line"]],
                    color="purple", label="Trendline", linewidth=1.5)
        entry = signal.get("entry_price", signal.get("entry", 0))
        sl = signal.get("stop_loss", signal.get("sl", 0))
        tp1 = signal.get("tp1", 0)
        if entry: ax.axhline(y=entry, color="blue", linestyle="--", linewidth=1, label="Entry: " + str(entry))
        if sl: ax.axhline(y=sl, color="red", linestyle="--", linewidth=1, label="SL: " + str(round(sl, 4)))
        if tp1: ax.axhline(y=tp1, color="green", linestyle="--", linewidth=1, label="TP1: " + str(round(tp1, 4)))
        ax.set_title(symbol + " - " + signal.get('direction', 'SIGNAL') + " Chart", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left")
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue()

def klines_to_df(klines):
    if not klines:
        return pd.DataFrame()
    # Binance ۱۲ ستون برمی‌گرداند ولی Bybit/OKX فقط ۶ ستون — هر دو را پشتیبانی کن
    n = len(klines[0])
    if n >= 6:
        cols = ["time", "open", "high", "low", "close", "volume"] + ["_%d" % i for i in range(1, n - 5)]
    else:
        cols = ["time", "open", "high", "low", "close", "volume"][:n]
    df = pd.DataFrame(klines, columns=cols)
    return df[["open", "high", "low", "close", "volume"]].astype(float)

class ChartImageAnalyzer:
    def __init__(self, api_key: str):
        if not GEMINI_AVAILABLE:
            LOGGER.error("Gemini not available: google-genai not installed.")
            self.client = None
            return
        if not api_key:
            LOGGER.error("Gemini API key not set.")
            self.client = None
            return
        try:
            self.client = genai.Client(api_key=api_key)
            LOGGER.info("Gemini client initialized.")
        except Exception as e:
            LOGGER.error("Gemini client init failed: " + str(e))
            self.client = None

    async def analyze_chart_image(self, image_bytes: bytes) -> dict:
        if not self.client:
            LOGGER.error("Gemini client is None.")
            return None
        try:
            prompt_text = (
                "Analyze this trading chart image. "
                "Return ONLY valid JSON with no markdown formatting: "
                '{"pattern_detected": "pattern name or None", '
                '"signal": "LONG or SHORT or NEUTRAL", '
                '"confidence_score": 0-100, '
                '"analysis_summary": "short analysis"}'
            )
            LOGGER.info("Sending {} bytes to Gemini...".format(len(image_bytes)))
            response = await asyncio.to_thread(
                self.client.models.generate_content,
                model=GEMINI_MODEL,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                    prompt_text
                ]
            )
            text = ""
            if hasattr(response, "text") and response.text:
                text = response.text
            elif hasattr(response, "parts") and response.parts:
                text = "".join([p.text for p in response.parts if hasattr(p, "text")])
            else:
                LOGGER.error("Unexpected Gemini response format: " + str(type(response)))
                return None
            text = text.replace("```json", "").replace("```", "").strip()
            LOGGER.info("Gemini raw response: " + text[:200] + "...")
            result = json.loads(text)
            LOGGER.info("Gemini parsed: " + str(result))
            return result
        except json.JSONDecodeError as e:
            LOGGER.error("Gemini returned invalid JSON: " + str(e))
            return None
        except Exception as e:
            LOGGER.error("Gemini analysis error: " + type(e).__name__ + ": " + str(e))
            return None

STRATEGIES = ("RSI+DMI Breakout", "Candle Setup", "HH/LL Breakout", "Trendline")
CONTEXT = ["s1","s2","s3","s4","btc4","tf1","tf4"]


def strategy_mask(name, alert="", book=False):
    parts = str(name).split(" + ")
    mask = sum(1 << i for i, label in enumerate(STRATEGIES[:3]) if label in parts)
    if book or "_TL_" in str(alert) or any("trendline" in p.lower() for p in parts):
        mask |= 8
    return mask


def context_values(mask, btc, one, four):
    codes = {"BULLISH":1, "BEARISH":-1, "NEUTRAL":0}
    return [int(bool(mask & (1 << i))) for i in range(4)] + [codes.get(t, -2) for t in (btc, one, four)]


def judge_minutes(rows, start, cursor, end, now_ms, side, entry, sl, tp):
    """Advance through contiguous closed bars only. Never infer intrabar order."""
    if side not in ("LONG", "SHORT") or not (0 < sl < entry < tp if side=="LONG" else 0 < tp < entry < sl):
        return "invalid", cursor
    minute = 60000
    expected = cursor or start // minute * minute
    if not rows:
        return ("gap" if now_ms >= end else None), cursor
    for bar in rows:
        t = int(bar[0])
        if t < expected:
            continue
        if t > expected:
            return ("gap" if now_ms >= end or expected < now_ms - 200*minute else None), expected
        if t + minute > now_ms:
            break
        hi, lo = float(bar[2]), float(bar[3])
        if not (0 < lo <= hi < float("inf")):
            return None, expected
        win = hi >= tp if side=="LONG" else lo <= tp
        loss = lo <= sl if side=="LONG" else hi >= sl
        if win or loss:
            if t < start or (win and loss):
                return "ambiguous", expected
            return ("good" if win else "bad"), expected
        expected += minute
        if expected >= end:
            return "expired", expected
    return None, expected


class AIEngine:
    FEATURE_COLS = [
        "rsi","spread_pct","vol_ratio","lower_wick_ratio","upper_wick_ratio",
        "trend_code","adx","plus_di","minus_di","price_to_sma7_ratio","atr_pct","orderbook_imbalance"
    ]
    def __init__(self):
        self.model = XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            reg_alpha=0.1, reg_lambda=1.5, eval_metric="logloss", random_state=42
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        # Eight samples is unsafe for a tree model. Require enough history and both classes.
        self.min_samples = int(os.getenv("AI_MIN_SAMPLES", "80"))
        self.min_class_samples = int(os.getenv("AI_MIN_CLASS_SAMPLES", "20"))
        self._training = False
        self.last_validation_accuracy = None
        self.comparison = []
        self.architecture = None
        self.last_test = None
        self.active_test = None
        self.load()

    def validation_stats(self):
        lines = ["🧠 *XGBoost* | " + ("فعال" if self.is_trained else "غیرفعال")]
        def score(result):
            correct, total = result
            return f"`{correct / total:.1%}` ({correct} از {total})"
        if self.is_trained:
            lines.append("دقت اعتبارسنجی مدل فعال | " + (score(self.active_test) if self.active_test else "ثبت نشده"))
        if self.last_test:
            passed = self.last_test[0] * 2 >= self.last_test[1]
            lines.append("آخرین آزمون زمانی مدل جدید | " + score(self.last_test) + (" ✅" if passed else " ❌"))
        else:
            lines.append("آزمون جدید هنوز انجام نشده")
        if self.architecture:
            lines.append("ورودی مدل فعال | " + self.architecture)
        lines.extend(self.comparison)
        return "\n".join(lines)

    def save(self):
        try:
            joblib.dump(self.model, MODEL_PATH)
            joblib.dump(self.scaler, SCALER_PATH)
            LOGGER.info("AI model saved.")
        except Exception as e:
            LOGGER.error("Save error: " + str(e))

    def load(self):
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            try:
                self.model = joblib.load(MODEL_PATH)
                self.scaler = joblib.load(SCALER_PATH)
                self.is_trained = True
                try:
                    value = self.model.get_booster().attr("validation_counts")
                    correct, total = json.loads(value)
                    if 0 <= correct <= total and total > 0:
                        self.active_test = (correct, total)
                except (TypeError, ValueError, AttributeError):
                    pass
                self.architecture = "جدید" if self.scaler.n_features_in_ > len(self.FEATURE_COLS) else "قبلی"
                LOGGER.info("AI model loaded.")
            except Exception as e:
                LOGGER.error("Load error: " + str(e))
                self.is_trained = False

    async def predict(self, features: Dict[str, float]) -> float:
        if not self.is_trained:
            return 0.50
        def _pred():
            model, scaler = self.model, self.scaler
            cols = list(scaler.feature_names_in_)
            df = pd.DataFrame([features])[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            Xs = scaler.transform(df)
            return float(model.predict_proba(Xs)[0][1])
        return await asyncio.to_thread(_pred)

    def confidence_label(self, prob: float) -> str:
        if prob >= 0.75: return "Very High"
        if prob >= 0.60: return "High"
        if prob >= 0.55: return "Moderate"
        return "Low"

    async def retrain(self):
        if self._training:
            return False
        self._training = True
        try:
            df = await db_fetch_df("""SELECT f.*, h.strategy AS strategy_name, h.resolved_at AS resolved_time,
                h.timestamp AS signal_time FROM trade_features f JOIN signal_history h ON h.alert_id=f.alert_id
                WHERE f.training_v1=1 AND f.outcome IN (0,1) ORDER BY h.timestamp,f.id""")
            if len(df) < self.min_samples or len(df["outcome"].unique()) < 2:
                LOGGER.info("Not enough data for training ({}, need at least {}).".format(len(df), self.min_samples))
                return False
            counts = df["outcome"].value_counts()
            if counts.get(0, 0) < self.min_class_samples or counts.get(1, 0) < self.min_class_samples:
                LOGGER.info("AI training skipped: class balance too small {}.".format(counts.to_dict()))
                return False

            def _train():
                local = df.copy()
                for c in self.FEATURE_COLS:
                    if c not in local.columns:
                        local[c] = 0.0
                X = local[self.FEATURE_COLS].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                y = local["outcome"].astype(int)
                meta = [context_values(int(r.strategy_mask) if pd.notna(r.strategy_mask) else
                                       strategy_mask(r.strategy_name, r.alert_id), r.btc4, r.tf1, r.tf4)
                        for r in local.itertuples()]
                X[CONTEXT] = pd.DataFrame(meta, index=X.index, columns=CONTEXT)

                # Time-ordered holdout: never shuffle future observations into the past.
                split = max(int(len(X) * 0.8), 1)
                if split >= len(X):
                    return False
                X_train, X_test = X.iloc[:split], X.iloc[split:]
                y_train, y_test = y.iloc[:split], y.iloc[split:]
                cutoff = str(local.signal_time.iloc[split])
                known = local.resolved_time.iloc[:split]
                eligible = known.isna() | (known.astype(str) < cutoff)
                X_train, y_train = X_train.loc[eligible], y_train.loc[eligible]
                if len(y_test) < 10 or len(y_train.unique()) < 2 or len(y_test.unique()) < 2:
                    LOGGER.info("AI validation skipped: insufficient temporal holdout diversity.")
                    return False

                pos = int((y_train == 1).sum()); neg = int((y_train == 0).sum())
                if pos < self.min_class_samples or neg < self.min_class_samples:
                    return False
                spw = float(neg / pos) if pos > 0 else 1.0
                def evaluate(cols):
                    scaler = StandardScaler()
                    model = XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.04,
                        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                        reg_alpha=0.1, reg_lambda=1.5, scale_pos_weight=spw,
                        eval_metric="logloss", random_state=42, n_jobs=1)
                    model.fit(scaler.fit_transform(X_train[cols]), y_train)
                    hits = model.predict(scaler.transform(X_test[cols])) == y_test.to_numpy()
                    return model, scaler, hits

                old = evaluate(self.FEATURE_COLS)
                new = evaluate(list(X.columns))
                n = len(y_test)
                a, b = int(old[2].sum()), int(new[2].sum())
                self.last_test = (b, n)
                self.last_validation_accuracy = b/n
                lines = [f"آزمون مشترک ({n} نمونه) | قبلی {a/n:.1%} | جدید {b/n:.1%}"]
                for i, label in enumerate(STRATEGIES, 1):
                    selected = X_test[f"s{i}"].to_numpy() == 1
                    size = int(selected.sum())
                    all_mask = X[f"s{i}"] == 1
                    history = f"{int(y[all_mask].sum())}/{int(all_mask.sum())}" if all_mask.any() else "—"
                    if size:
                        lines.append(f"S{i} {label} | کل برد {history} | آزمون {size} | دقت قبلی {old[2][selected].mean():.1%} | جدید {new[2][selected].mean():.1%}")
                    else:
                        lines.append(f"S{i} {label} | کل برد {history} | بدون نمونه در آزمون")
                lines.append("سیگنال ترکیبی در آمار هر استراتژی مربوط شمرده می‌شود.")
                self.comparison = lines
                LOGGER.info("Strategy validation: %s", " | ".join(lines[1:]))
                LOGGER.info("Paired validation old=%d new=%d n=%d train=%d", a,b,n,len(y_train))
                use_new = b > a
                best = max(a,b)
                if best * 2 < n or (self.is_trained and not use_new):
                    LOGGER.info("Keeping existing model after paired test")
                    return False
                candidate, scaler, _ = new if use_new else old
                cols = list(X.columns) if use_new else self.FEATURE_COLS
                candidate.fit(scaler.fit_transform(X[cols]), y)
                val_acc = best / n
                selected_test = (best, n)
                LOGGER.info("Selected %s architecture", "context" if use_new else "baseline")
                candidate.get_booster().set_attr(validation_counts=json.dumps(selected_test))
                self.model = candidate
                self.scaler = scaler
                self.architecture = "جدید" if use_new else "قبلی"
                self.active_test = selected_test
                self.is_trained = True
                self.save()
                LOGGER.info("AI validation {:.1%}; model trained on {} trades.".format(val_acc, len(X)))
                return True

            ok = await asyncio.to_thread(_train)
            return bool(ok)
        except Exception as e:
            LOGGER.error("Retrain error: " + str(e))
            return False
        finally:
            self._training = False

# ==========================================================
# 8. Signal Analysis
# ==========================================================
# ==========================================================
# 8. Signal Analysis (3 New Strategies)
# ==========================================================
def _swing_high(H, order=5):
    """Find swing high from High prices list"""
    for i in range(len(H) - 1, order - 1, -1):
        if i - order < 0 or i + order >= len(H):
            continue
        left = H[i - order : i]
        right = H[i + 1 : i + order + 1]
        if H[i] > max(left) and H[i] > max(right):
            return H[i]
    return None


def _swing_low(L, order=5):
    """Find swing low from Low prices list"""
    for i in range(len(L) - 1, order - 1, -1):
        if i - order < 0 or i + order >= len(L):
            continue
        left = L[i - order : i]
        right = L[i + 1 : i + order + 1]
        if L[i] < min(left) and L[i] < min(right):
            return L[i]
    return None


def _parse_event_times(raw):
    out = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(datetime.strptime(part, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc))
        except Exception:
            LOGGER.warning("Bad NEWS_MANUAL_EVENTS entry: " + part)
    return out

def news_blackout_active():
    """Returns (active: bool, reason: str). Checks FOMC calendar + manual events (all UTC)."""
    if not NEWS_BLACKOUT_ENABLED:
        return False, ""
    now = datetime.now(timezone.utc)
    events = _parse_event_times(",".join(FOMC_DATES_2026))
    if NEWS_MANUAL_EVENTS:
        events += _parse_event_times(NEWS_MANUAL_EVENTS)
    for ev in events:
        start = ev - timedelta(minutes=NEWS_BLACKOUT_BEFORE_MIN)
        end = ev + timedelta(minutes=NEWS_BLACKOUT_AFTER_MIN)
        if start <= now <= end:
            return True, ev.strftime("%Y-%m-%d %H:%M UTC")
    return False, ""

async def fetch_news_sentiment(session, symbol):
    """CryptoPanic sentiment for a coin. Returns (bull_ratio, n_votes) or (None, 0)."""
    if not NEWS_SENTIMENT_FILTER or not CRYPTOPANIC_API_KEY:
        return None, 0
    currency = symbol.replace("USDT", "").replace("USD", "")
    try:
        url = "https://cryptopanic.com/api/free/v1/posts/?auth_token={}&currencies={}&filter=rising".format(
            CRYPTOPANIC_API_KEY, currency)
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status != 200:
                return None, 0
            data = await r.json()
        bull = bear = 0
        for p in (data.get("results") or [])[:20]:
            votes = p.get("votes") or {}
            bull += int(votes.get("positive", 0) or 0)
            bear += int(votes.get("negative", 0) or 0)
        total = bull + bear
        if total < NEWS_MIN_VOTES:
            return None, 0
        return bull / float(total), total
    except Exception as e:
        LOGGER.error("News sentiment error {}: {}".format(symbol, e))
        return None, 0

def calc_ema(values, period):
    """Exponential Moving Average; returns None if not enough data"""
    if not values or len(values) < period or period < 1:
        return None
    k = 2.0 / (period + 1)
    ema = sum(values[:period]) / period
    for v in values[period:]:
        ema = v * k + ema * (1 - k)
    return ema

def _pivot_points(H, L, order):
    """Find swing highs and lows with indices: returns (ph, pl) lists of (index, price)"""
    ph = []
    pl = []
    for i in range(order, len(H) - order):
        if H[i] == max(H[i-order:i+order+1]):
            ph.append((i, H[i]))
        if L[i] == min(L[i-order:i+order+1]):
            pl.append((i, L[i]))
    return ph, pl

import trendline_book as tl


def analyze_signal(klines, symbol, interval, htf_s, htf_r, h4_trend="NEUTRAL", h1_trend="NEUTRAL",
                   h1_ob=None, h1_fvg=None, h1_liq=None, max_sl=2.0, paper=None, book_mode=None):
    """15m entry engine. 4H is directional bias, 1H is structure, 15m is execution."""
    if not klines or len(klines) < 80:
        return None
    h1_ob = h1_ob or []; h1_fvg = h1_fvg or []; h1_liq = h1_liq or []
    closed = klines[:-1]  # never use the still-forming candle for a signal
    O = [float(k[1]) for k in closed]; H = [float(k[2]) for k in closed]
    L = [float(k[3]) for k in closed]; C = [float(k[4]) for k in closed]; V = [float(k[5]) for k in closed]
    live = float(klines[-1][4])
    rsi = calc_rsi(C); rsi_prev = calc_rsi(C[:-1]) if len(C) > 15 else rsi
    atr = calc_atr(H, L, C); pdi, mdi, adx = calc_dmi(H, L, C)
    sma7 = sum(C[-7:]) / 7.0
    ema20 = calc_ema(C, 20) or sma7
    co, ch, cl, cc, cv = O[-1], H[-1], L[-1], C[-1], V[-1]
    body = abs(cc - co); rng = ch - cl
    if rng <= 0 or atr <= 0 or cc <= 0:
        return None
    uw = ch - max(co, cc); lw = min(co, cc) - cl
    spread_pct = rng / max(cl, 1e-12) * 100.0
    ph, pl = find_pivots(H, L); trend = dow_trend(ph, pl)
    avg_v20 = sum(V[-21:-1]) / 20.0 if len(V) >= 21 else max(cv, 1.0)
    vol_ratio = cv / avg_v20 if avg_v20 > 0 else 1.0

    # ---------- helpers ----------
    def rsi_history(n=20):
        vals=[]
        for i in range(max(15, len(C)-n-1), len(C)-1):
            vals.append(calc_rsi(C[:i+1]))
        return vals
    def recent_di_cross(direction, lookback=S1_DI_CROSS_LOOKBACK):
        # Calculate actual +DI/-DI crossover on completed candles only.
        vals=[]
        for cut in range(lookback, -1, -1):
            hh, ll, cc2 = H[:-cut] if cut else H, L[:-cut] if cut else L, C[:-cut] if cut else C
            if len(cc2) < 40: continue
            pp, mm, _ = calc_dmi(hh, ll, cc2)
            vals.append((pp, mm))
        if len(vals) < 2: return False
        for a,b in zip(vals[:-1], vals[1:]):
            if direction == "LONG" and a[0] <= a[1] and b[0] > b[1]: return True
            if direction == "SHORT" and a[1] <= a[0] and b[1] > b[0]: return True
        return False
    def near_level(price, levels, pct=1.5):
        return any(lvl > 0 and abs(price-lvl)/lvl*100 <= pct for lvl in levels)
    def range_regime():
        if adx < RANGE_ADX_THRESHOLD: return True
        r20=(max(H[-20:])-min(L[-20:]))/cc*100
        atr_pct=atr/cc*100
        return r20 < max(1.5*atr_pct, 1.0)

    # ---------- Strategy 1: RSI + real DI cross + ADX + momentum ----------
    rv = rsi_history(20); prev_hi = max(rv) if rv else rsi_prev; prev_lo = min(rv) if rv else rsi_prev
    s1_long = (rsi >= S1_RSI_LONG and rsi > rsi_prev and rsi >= prev_hi and
               pdi > mdi and adx >= S1_MIN_ADX and recent_di_cross("LONG") and
               vol_ratio >= S1_MIN_VOLUME_RATIO and cc > ema20)
    s1_short = (rsi <= S1_RSI_SHORT and rsi < rsi_prev and rsi <= prev_lo and
                mdi > pdi and adx >= S1_MIN_ADX and recent_di_cross("SHORT") and
                vol_ratio >= S1_MIN_VOLUME_RATIO and cc < ema20)

    # ---------- Strategy 2: reversal candle + location + volume + prior candle ----------
    shadow_big=S2_SHADOW_BIG; shadow_small=S2_SHADOW_SMALL
    s2_vol_ok = vol_ratio >= S2_VOLUME_RATIO
    s2_near_support = near_level(cl, htf_s, S2_SR_PROXIMITY_PCT) if S2_SR_FILTER else True
    s2_near_resistance = near_level(ch, htf_r, S2_SR_PROXIMITY_PCT) if S2_SR_FILTER else True
    close_pos = (cc-cl)/rng
    prev_bear = O[-2] > C[-2] if len(C) >= 2 else False
    prev_bull = O[-2] < C[-2] if len(C) >= 2 else False
    s2_long = (lw >= shadow_big*body and uw <= shadow_small*body and close_pos >= 0.60 and
               prev_bear and s2_vol_ok and s2_near_support and cc >= cl and cc <= ema20*1.01)
    s2_short = (uw >= shadow_big*body and lw <= shadow_small*body and close_pos <= 0.40 and
                prev_bull and s2_vol_ok and s2_near_resistance and cc >= ema20*0.99)

    # ---------- Strategy 3: confirmed swing breakout + volume + body + anti-fakeout ----------
    swing_order=5; hh=_swing_high(H, swing_order); ll=_swing_low(L, swing_order)
    body_ratio=body/rng; range_market=range_regime()
    s3_long = bool(hh is not None and cc > hh + S3_BREAKOUT_ATR_BUFFER*atr and
                   vol_ratio >= S3_VOLUME_RATIO and body_ratio >= S3_MIN_BODY_RATIO and cc > sma7 and
                   (cc-hh)/atr <= MAX_BREAKOUT_EXTENSION_ATR and not range_market)
    s3_short = bool(ll is not None and cc < ll - S3_BREAKOUT_ATR_BUFFER*atr and
                    vol_ratio >= S3_VOLUME_RATIO and body_ratio >= S3_MIN_BODY_RATIO and cc < sma7 and
                    (ll-cc)/atr <= MAX_BREAKOUT_EXTENSION_ATR and not range_market)

    # ---------- Direction must respect 4H bias; 1H structure is also required ----------
    # TL_STRICT_FILTERS=1 restores all five optional checks for strategy 4.
    loose_tl = book_mode == "only" or not tl.enabled("STRICT_FILTERS")
    candidates=[]
    for direction in ("LONG","SHORT"):
        if direction == "LONG":
            active=[(s1_long,S1_SCORE,"RSI+DMI Breakout"),(s2_long,S2_SCORE,"Candle Setup"),(s3_long,S3_SCORE,"HH/LL Breakout")]
            if book_mode != "only" and (h4_trend != "BULLISH" or h1_trend != "BULLISH"):
                continue
        else:
            active=[(s1_short,S1_SCORE,"RSI+DMI Breakout"),(s2_short,S2_SCORE,"Candle Setup"),(s3_short,S3_SCORE,"HH/LL Breakout")]
            if book_mode != "only" and (h4_trend != "BEARISH" or h1_trend != "BEARISH"):
                continue
        if body == 0:
            active = []
        side = 1 if direction == "LONG" else -1
        book = None
        if book_mode != "skip" and (book_mode == "only" or paper is None or paper.permits(symbol, direction, cc)):
            book = tl.detect(O,H,L,C,ph,pl,atr,side,htf_r if side==1 else htf_s,
                             float("inf") if loose_tl else max_sl)
        if book_mode == "only" and not book:
            continue
        if book:
            # A relaxed alert belongs solely to TL even when another pattern overlaps.
            if loose_tl:
                active = []
            active.append((True, 35, book["name"]))
        score=sum(w for ok,w,_ in active if ok)
        names=[name for ok,_,name in active if ok]
        if not names: continue
        score += MTF_4H_SCORE + MTF_1H_SCORE
        if adx >= 25: score += 5
        if vol_ratio >= 1.5: score += 5
        if (book and loose_tl) or score >= MIN_SIGNAL_SCORE:
            candidates.append((min(score,100),direction,names,book))
    if not candidates:
        return None
    candidates.sort(reverse=True); score,direction,names,book=candidates[0]

    # Keep risk calculation unchanged in spirit: ATR-based structural stop, with max_sl guard.
    if direction == "LONG":
        structural = min(L[-3:])
        sl = structural - 0.15*atr
        if sl >= cc: sl = cc - 1.5*atr
        risk = cc-sl
    else:
        structural = max(H[-3:])
        sl = structural + 0.15*atr
        if sl <= cc: sl = cc + 1.5*atr
        risk = sl-cc
    if book:
        sl = book["stop"]
        risk = abs(cc-sl)
    sl_pct=(risk/cc)*100 if cc>0 else 999
    relaxed = bool(book and loose_tl)
    if risk <= 0 or (not relaxed and sl_pct > max_sl): return None
    tp_mult=(2.0,5.0,7.0)
    if direction == "LONG": tp=[round(cc+risk*m,5) for m in tp_mult]
    else: tp=[round(cc-risk*m,5) for m in tp_mult]
    if book:
        tp = book["targets"]
    if not relaxed and abs((live-cc)/cc)*100 > MAX_SLIPPAGE: return None
    return {
        "strategy":" + ".join(names), "direction":direction, "entry_price":cc,
        "book":book, "tl_relaxed":relaxed, "stop_loss":sl if book else round(sl,5), "sl_percent":round(sl_pct,2), "tp1":tp[0], "tp2":tp[1], "tp3":tp[2],
        "rsi":rsi,"rsi_prev":rsi_prev,"adx":adx,"trend":trend,"sma7":round(sma7,5),"atr":atr,
        "live":live,"vol_spike":vol_ratio>=1.2,"lower_wick_ratio":round(lw/rng,4),"upper_wick_ratio":round(uw/rng,4),
        "price_to_sma7_ratio":round(cc/sma7,4),"atr_pct":round(atr/cc*100,4),"spread_pct":round(spread_pct,4),
        "vol_ratio":round(vol_ratio,4),"trend_code":1 if trend=="BULLISH" else (-1 if trend=="BEARISH" else 0),
        "plus_di":pdi,"minus_di":mdi,"h4_trend":h4_trend,"h1_trend":h1_trend,
        "h1_ob_count":len(h1_ob),"h1_fvg_count":len(h1_fvg),"h1_liq_count":len(h1_liq),
        "signal_score":round(score,1),"range_market":range_market
    }

# ==========================================================
# 9. Telegram Manager (Signal Only + Feedback + Chart Analysis)
# ==========================================================
class TelegramManager:
    def __init__(self, token, chat_id, chart_analyzer=None, ai_engine=None, allowed_users=None):
        self.bot = Bot(token=token)
        self.chat_id = int(chat_id) if str(chat_id).lstrip("-").isdigit() else chat_id
        self.destination_retry = 0
        self.send_lock = asyncio.Lock()
        self.next_send = 0.0
        self.sent_alerts = {}
        self.chart_analyzer = chart_analyzer
        self.ai_engine = ai_engine
        self.allowed_users = allowed_users or []

    def is_authorized(self, user_id):
        if not self.allowed_users:
            return True
        return user_id in self.allowed_users

    async def send(self, text, reply_markup=None, chat_id=None, retries=3):
        async with self.send_lock:
            return await self._send_serial(text, reply_markup, chat_id, retries)

    async def _send_serial(self, text, reply_markup, chat_id, retries):
        target = chat_id if chat_id is not None else self.chat_id
        if chat_id is None and time.monotonic() < self.destination_retry:
            return None
        for i in range(retries):
            try:
                await asyncio.sleep(max(0, self.next_send - time.monotonic()))
                self.next_send = time.monotonic() + 3.2
                m = await self.bot.send_message(chat_id=target, text=text, parse_mode=ParseMode.MARKDOWN, reply_markup=reply_markup)
                return m
            except RetryAfter as exc:
                delay = exc.retry_after
                seconds = delay.total_seconds() if isinstance(delay, timedelta) else float(delay)
                self.next_send = max(self.next_send, time.monotonic() + seconds + 1)
                LOGGER.warning("Telegram send paused %.1fs (attempt %d)", seconds + 1, i + 1)
                if i + 1 == retries:
                    LOGGER.error("Telegram send exhausted retries after flood control")
                    return None
            except Exception as e:
                if "chat not found" in str(e).lower():
                    if chat_id is None:
                        self.destination_retry = time.monotonic() + 60
                    LOGGER.error("Telegram chat not found. Check destination with /chatid.")
                    return None
                if i == retries - 1:
                    LOGGER.error("TG error: " + str(e))
                    return None
                await asyncio.sleep(2 ** i)

    async def notify_signal(self, signal, symbol, interval, ai_prob, ai_conf, ob_data, btc_trend, alert_id, gemini_result=None, ob_conf_score=None, ob_quality_status=None):
        tv = "https://www.tradingview.com/chart/?symbol=BINANCE:{}".format(symbol)
        dir_emoji = "🟢" if signal["direction"] == "LONG" else "🔴"
        conf_emoji = "🔥" if ai_prob >= 0.75 else ("✅" if ai_prob >= 0.60 else ("⚠️" if ai_prob >= 0.55 else "❓"))

        ob_quality = ""
        if ob_conf_score is not None:
            if ob_conf_score >= 0.7: ob_quality = "🟢 Strong OB | قوی"
            elif ob_conf_score >= 0.4: ob_quality = "🟡 Neutral OB | متوسط"
            else: ob_quality = "🔴 Weak OB | ضعیف"

        ob_filter_status = ""
        if ob_quality_status:
            ob_filter_status = "\n🔍 *OB Auto Filter | فیلتر خودکار:* `{}`".format(ob_quality_status)

        gemini_text = ""
        if gemini_result:
            gemini_text = (
                "\n🧠 *Gemini Vision Analysis | تحلیل تصویری:*\n"
                "• Pattern | الگو: `{}`\n"
                "• Signal | سیگنال: `{}`\n"
                "• Confidence | اطمینان: `{}`\n"
                "• Summary | خلاصه: _{}_"
            ).format(
                str(gemini_result.get('pattern_detected', 'N/A')),
                str(gemini_result.get('signal', 'N/A')),
                str(gemini_result.get('confidence_score', 'N/A')),
                str(gemini_result.get('analysis_summary', 'N/A'))
            )

        # فشار خریدار/فروشنده بر اساس عدم تعادل اردربوک
        _imb_val = ob_data['imbalance']
        if _imb_val >= 0.3:
            ob_pressure = "خریدارها زیادتر هستند 🟢"
        elif _imb_val <= -0.3:
            ob_pressure = "فروشنده‌ها زیادتر هستند 🔴"
        else:
            ob_pressure = "خریدار و فروشنده تقریباً برابر هستند ⚪"

        msg = (
            "🚨 *NEW TRADING SIGNAL* 🚨\n"
            "🪙 *Symbol |* `#{symbol}` |  {direction} {emoji} | {interval}\n"
            "🤖 *AI |* {conf} `{ai}`      💵 *Entry Price |* `{entry}`\n"
            "🎯 *Strategy |* {strategy}\n"
            "📈 *Signal Score |* `{score}/100`\n"
            "📖 *Order Book*\n"
            "├ ⚖️ Imbalance | `{imb}`\n"
            "├ 📊 Depth | `{bid:,.0f}` / `{ask:,.0f}`\n"
            "└ 💪 فشار | {pressure}"
        ).format(
            symbol=symbol,
            direction=signal['direction'], emoji=dir_emoji,
            strategy=signal['strategy'], score=signal.get("signal_score", 0),
            interval=interval,
            entry=str(signal['entry_price']),
            conf=conf_emoji, ai="{:.0%}".format(ai_prob),
            imb="{:.2f}".format(ob_data['imbalance']),
            bid=ob_data['bid_depth'], ask=ob_data['ask_depth'],
            pressure=ob_pressure
        )

        kb = InlineKeyboardMarkup([
            [InlineKeyboardButton("📊 TradingView", url=tv)],
            [
                InlineKeyboardButton("✅ Good Signal | سیگنال خوب", callback_data="good|" + alert_id),
                InlineKeyboardButton("❌ Bad Signal | سیگنال بد", callback_data="bad|" + alert_id)
            ]
        ])
        if signal.get("book"):
            msg += tl.summary(signal)
        return await self.send(msg, reply_markup=kb)

    async def notify_feedback(self, alert_id, feedback_type):
        label = "Good signal (sample recorded) ✅ | سیگنال خوب (نمونه ثبت شد)" if feedback_type == "good" else "Bad signal (sample recorded) ❌ | سیگنال بد (نمونه ثبت شد)"
        m = await self.send("Feedback recorded | بازخورد ثبت شد: " + label)
        # 🗑️ بعد از ۳ ثانیه خودش حذف شود تا چت پر نشود
        if m:
            async def _auto_delete(msg):
                await asyncio.sleep(3)
                try:
                    await self.bot.delete_message(chat_id=msg.chat_id, message_id=msg.message_id)
                except Exception:
                    pass
            asyncio.create_task(_auto_delete(m))


    async def command_listener(self):
        # Let the previous Render instance drain before taking over long polling.
        # This runs in its own task, so outgoing signals are not delayed.
        if os.getenv("RENDER") or os.getenv("RENDER_SERVICE_ID"):
            await asyncio.sleep(40)
        last_id = 0
        delay = 10
        ready = False
        while True:
            try:
                try:
                    updates = await self.bot.get_updates(
                        offset=last_id + 1, timeout=5,
                        allowed_updates=["message", "callback_query"])
                except Conflict as exc:
                    ready = False
                    cause = "webhook" if "webhook" in str(exc).lower() else "another poller"
                    LOGGER.warning("Telegram polling conflict (%s), retry in %ds", cause, delay)
                    await asyncio.sleep(delay)
                    delay = min(120, delay * 2)
                    continue
                if not ready:
                    LOGGER.info("Telegram polling ready: getUpdates succeeded")
                    ready = True
                delay = 10
                for u in updates:
                    last_id = u.update_id

                    # Authorization check
                    user_id = None
                    if u.message and u.message.from_user:
                        user_id = u.message.from_user.id
                    elif u.callback_query and u.callback_query.from_user:
                        user_id = u.callback_query.from_user.id

                    if user_id and not self.is_authorized(user_id):
                        LOGGER.warning("Unauthorized access from user: {}".format(user_id))
                        if u.message:
                            try:
                                await self.send(
                                    chat_id=u.message.chat_id, 
                                    text="⛔ Access denied. You are not authorized to use this bot."
                                )
                            except: pass
                        continue

                    cid = u.message.chat_id if u.message else (u.callback_query.message.chat_id if u.callback_query else self.chat_id)

                    if u.message and u.message.text:
                        cmd = u.message.text.strip().split("@")[0].lower()
                        parts = cmd.split()

                        if not parts:
                            continue
                        if parts[0] in ("/chatid", "/start"):
                            same = str(cid) == str(self.chat_id)
                            status = "شناسه با مقصد ربات یکسان است." if same else "شناسه با مقدار تنظیم‌شده فرق دارد."
                            if same:
                                self.destination_retry = 0
                            await self.send(f"شناسه این چت: `{cid}`\\n{status}".replace("\\n", "\n"), chat_id=cid)
                            continue
                        if parts[0] == "/stats":
                            rows = await db_execute("SELECT key, value FROM bot_stats")
                            stats = {r[0]: r[1] for r in rows}
                            total = stats.get("total_signals", 0)
                            good = stats.get("feedback_good", 0)
                            bad = stats.get("feedback_bad", 0)
                            total_fb = good + bad
                            accuracy = round(good / total_fb * 100, 1) if total_fb > 0 else 0
                            msg = (
                                "📊 *Bot Statistics | آمار ربات*\n\n"
                                "🔢 *Total Signals | کل سیگنال‌ها:* `{}`\n"
                                "👍 *Good Feedback | بازخورد خوب:* `{}`\n"
                                "👎 *Bad Feedback | بازخورد بد:* `{}`\n"
                                "🎯 *بازخورد مثبت:* `{}`\n\n{}\n\n"
                                "🚫 *OB Rejected | رد OB:* `{}`\n"
                                "🚫 *Spread Rejected | رد اسپرد:* `{}`\n"
                                "🚫 *OB Quality Rejected | رد کیفیت:* `{}`\n"
                                "🚫 *OB Depth Rejected | رد عمق:* `{}`\n"
                                "🚫 *OB Stop Hunt Rejected | رد شکار استاپ:* `{}`\n"
                                "🚫 *OB Slippage Rejected | رد لغزش:* `{}`"
                            ).format(
                                str(total),
                                str(good),
                                str(bad),
                                f"{accuracy:.1f}%" if total_fb else "بدون بازخورد",
                                self.ai_engine.validation_stats(),
                                str(stats.get('ob_rejected', 0)),
                                str(stats.get('spread_rejected', 0)),
                                str(stats.get('ob_quality_rejected', 0)),
                                str(stats.get('ob_depth_rejected', 0)),
                                str(stats.get('ob_stop_hunt_rejected', 0)),
                                str(stats.get('ob_slippage_rejected', 0))
                            )
                            msg += "\n" + getattr(self, "cmc_status", "CoinMarketCap | در حال بررسی")
                            await self.send(msg, chat_id=cid)

                        elif parts[0] == "/result" and len(parts) >= 3:
                            alert_id = parts[1]
                            result = parts[2].lower()
                            if result in ("win", "loss"):
                                fb_type = "good" if result == "win" else "bad"
                                if not await record_feedback(alert_id, fb_type):
                                    await self.send("No matching training row | نمونهٔ آموزشی مرتبط پیدا نشد", chat_id=cid)
                                    continue

                                # Update stats
                                await db_execute("UPDATE bot_stats SET value = value + 1 WHERE key = 'feedback_{}'".format(fb_type))

                                await self.send(
                                    "✅ *Result recorded | نتیجه ثبت شد*\n\n"
                                    "Alert ID: `{}`\n"
                                    "Result: `{}`\n\n"
                                    "Training sample recorded. | نمونهٔ آموزشی ثبت شد.".format(alert_id, result.upper()),
                                    chat_id=cid
                                )

                                # Trigger AI retrain
                                asyncio.create_task(self.ai_engine.retrain())
                            else:
                                await self.send(
                                    "❌ *Invalid result | نتیجه نامعتبر*\n\n"
                                    "Usage: `/result ALERT_ID win` or `/result ALERT_ID loss`",
                                    chat_id=cid
                                )

                        elif parts[0] == "/analyze":
                            msg = (
                                "🖼️ *Chart Analysis | تحلیل چارت*\n\n"
                                "▫️ عکس چارتت رو بفرست\n"
                                "▫️ ربات خودکار تحلیل می‌کنه\n"
                                "▫️ Gemini AI الگو رو تشخیص می‌ده"
                            )
                            await self.send(msg, chat_id=cid)

                        elif parts[0] == "/help":
                            msg = (
                                "🤖 *Control Menu | منوی کنترل*\n\n"
                                "▫️ `/stats` — Statistics | آمار\n"
                                "▫️ `/result ALERT_ID win/loss` — Report result | گزارش نتیجه\n"
                                "▫️ `/analyze` — Chart analysis | تحلیل چارت\n"
                                "▫️ `/help` — Help | راهنما\n\n"
                                "💡 *How to use | نحوه استفاده:*\n"
                                "1. Wait for signal | منتظر سیگنال بمون\n"
                                "2. Trade manually | خودت ترید کن\n"
                                "3. Report result with `/result` | نتیجه رو گزارش بده"
                            )
                            await self.send(msg, chat_id=cid)

                    # Photo/image analysis removed per user request - images are ignored
                    if u.message and (u.message.photo or u.message.document):
                        LOGGER.info("Image received - image analysis is disabled, ignoring.")

                    if u.callback_query:
                        cq = u.callback_query
                        data = cq.data or ""
                        parts = data.split("|")
                        if len(parts) == 2:
                            fb_type, alert_id = parts[0], parts[1]
                            if fb_type in ("good", "bad"):
                                if not await record_feedback(alert_id, fb_type):
                                    await self.bot.answer_callback_query(cq.id, text="نمونهٔ آموزشی مرتبط پیدا نشد")
                                    continue
                                await db_execute("UPDATE bot_stats SET value = value + 1 WHERE key = 'feedback_{}'".format(fb_type))
                                await self.notify_feedback(alert_id, fb_type)

                                # 🏷️ علامت‌گذاری روی خود پیام سیگنال تا معلوم شود فیدبک خورده
                                try:
                                    _orig = cq.message.text or ""
                                    _mark = "✅ *Feedback: Good | فیدبک: خوب*" if fb_type == "good" else "❌ *Feedback: Bad | فیدبک: بد*"
                                    if "Feedback:" in _orig:
                                        _new_text = _orig.split("────────────────")[0].rstrip() + "\n────────────────\n" + _mark
                                    else:
                                        _new_text = _orig + "\n────────────────\n" + _mark
                                    await self.bot.edit_message_text(
                                        chat_id=cq.message.chat_id,
                                        message_id=cq.message.message_id,
                                        text=_new_text,
                                        parse_mode="Markdown"
                                    )
                                    # دکمه‌های ✅/❌ را بردار، فقط TradingView بماند
                                    try:
                                        _tv_row = cq.message.reply_markup.inline_keyboard[0]
                                        await self.bot.edit_message_reply_markup(
                                            chat_id=cq.message.chat_id,
                                            message_id=cq.message.message_id,
                                            reply_markup=InlineKeyboardMarkup([_tv_row])
                                        )
                                    except Exception:
                                        pass
                                except Exception as _ee:
                                    LOGGER.warning("Could not mark signal message: {}".format(_ee))

                                # Trigger AI retrain
                                asyncio.create_task(self.ai_engine.retrain())

                                # Answer callback immediately to remove loading indicator
                                try:
                                    await self.bot.answer_callback_query(cq.id)
                                except Exception as e:
                                    LOGGER.warning("Could not answer callback: {}".format(e))
            except Exception as e:
                LOGGER.error("Command listener: " + str(e))
            await asyncio.sleep(2)

# ==========================================================
# 10. Main Signal Bot
# ==========================================================
class SignalBot:
    def __init__(self):
        self.paper = tl.Paper()
        self.book_sent = {}
        self.ai = AIEngine()
        self.chart_analyzer = ChartImageAnalyzer(GEMINI_API_KEY)
        self.tg = TelegramManager(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, self.chart_analyzer, self.ai, ALLOWED_USER_IDS)
        self.btc_trend = "NEUTRAL"
        self.btc_pause_until = 0
        self.symbol_cache = {"symbols": [], "last_update": 0, "volumes": {}}
        self.check_interval = CHECK_INTERVAL_SECONDS
        # Signal filtering counters
        self._daily_signals_count = 0
        self._last_signal_date = ""
        self._sent_signals_today = set()

    async def start(self):
        await init_database()
        LOGGER.info("CMC listings: %s", "configured" if COINMARKETCAP_API_KEY.strip() else "missing API key")
        LOGGER.info("Futures candle sources: %s", ", ".join(ex["name"] for ex in KLINES_EXCHANGES))
        saved = await db_execute("SELECT value FROM bot_stats WHERE key='binance_resume'")
        if saved:
            binance_limiter.pause(max(0, saved[0][0] - time.time()))
        else:
            # First rollout may overlap a ban reported by the previous version.
            binance_limiter.pause(3600)
            await db_execute("INSERT OR IGNORE INTO bot_stats(key,value) VALUES ('binance_resume',?)",
                             (int(time.time()) + 3601,))
        LOGGER.info("Trendline standalone mode: %s", tl.enabled("BOOK_ONLY", "1") and tl.enabled("ENABLED", "1"))
        asyncio.create_task(self.tg.command_listener())
        try:
            await asyncio.wait_for(self.tg.bot.get_chat(chat_id=self.tg.chat_id), timeout=8)
            LOGGER.info("Telegram destination resolved")
        except Exception as exc:
            LOGGER.warning("Telegram destination lookup failed: %s", type(exc).__name__)
        # 🧠 اگر مدل AI پاک شده (deploy جدید) ولی تاریخچه فیدبک در دیتابیس هست، دوباره آموزش بده
        if not self.ai.comparison:
            try:
                _ok = await self.ai.retrain()
                if _ok:
                    LOGGER.info("AI re-trained from saved feedback history after restart 🧠✅")
            except Exception as _re:
                LOGGER.warning("AI startup retrain skipped: " + str(_re))
        # 🤖 خودآموزی خودکار: ربات نتیجهٔ سیگنال‌ها را خودش تشخیص می‌دهد و مدل را آموزش می‌دهد
        if AUTO_LEARN_ENABLED:
            asyncio.create_task(self.auto_learn_loop())
        LOGGER.info("Signal Bot ready. Mode: CRYPTO + PAXG GOLD ONLY + AI Learning from Feedback")

    async def auto_learn_loop(self):
        """حلقهٔ خودآموزی: هر چند دقیقه نتیجهٔ سیگنال‌های باز را تشخیص می‌دهد و مدل را آموزش می‌دهد"""
        if not AUTO_LEARN_ENABLED:
            return
        await asyncio.sleep(30)
        async with aiohttp.ClientSession() as session:
            while True:
                try:
                    await self.auto_label_signals(session)
                except Exception as e:
                    LOGGER.error("Auto learn loop: " + str(e))
                await asyncio.sleep(AUTO_LEARN_CHECK_MINUTES * 60)

    async def auto_label_signals(self, session):
        """سیگنال‌های بدون نتیجه را با قیمت بازار برچسب‌گذاری می‌کند (برد/باخت) و مدل را آموزش می‌دهد"""
        try:
            rows = await db_execute(
                "SELECT alert_id, symbol, interval, direction, entry_price, stop_loss, tp1, timestamp, checked_ms "
                "FROM signal_history WHERE feedback IS NULL AND label_status IS NULL AND alert_id IN (SELECT alert_id FROM trade_features WHERE training_v1=1)"
            )
        except Exception as e:
            LOGGER.error("Auto learn query error: " + str(e))
            return
        labeled = 0
        now = datetime.now(timezone.utc)
        minute_cache = {}
        for r in rows:
            try:
                alert_id, symbol, interval, direction = r[0], r[1], r[2], r[3]
                entry = float(r[4] or 0); sl = float(r[5] or 0); tp1 = float(r[6] or 0)
                try:
                    ts_dt = datetime.fromisoformat(str(r[7]).replace("Z", "+00:00"))
                    if ts_dt.tzinfo is None:
                        ts_dt = ts_dt.replace(tzinfo=timezone.utc)
                except Exception:
                    continue
                age_min = (now - ts_dt).total_seconds() / 60.0
                if age_min < AUTO_LEARN_MIN_MINUTES:
                    continue  # خیلی تازه — هنوز صبر کن
                if symbol not in minute_cache:
                    minute_cache[symbol] = await fetch_klines(session, symbol, "1m")
                start = int(ts_dt.timestamp() * 1000)
                end = (start // 60000) * 60000 + AUTO_LEARN_MAX_HOURS * 3600000
                fb, cursor = judge_minutes(minute_cache[symbol], start, r[8], end,
                                           int(now.timestamp()*1000), direction, entry, sl, tp1)
                if fb not in ("good", "bad"):
                    if fb or cursor != r[8]:
                        await db_execute("UPDATE signal_history SET checked_ms=?, label_status=? WHERE alert_id=? AND feedback IS NULL",
                                         (cursor, fb, alert_id))
                    if fb:
                        LOGGER.info("Auto-label excluded %s: %s", alert_id, fb)
                    continue
                outcome = int(fb == "good")
                if not await record_feedback(alert_id, fb, automatic=True):
                    continue
                labeled += 1
                LOGGER.info("Auto-learn labeled {} {} -> {} (outcome {})".format(symbol, direction, fb, outcome))
            except Exception as e:
                LOGGER.error("Auto learn row error: " + str(e))
        if labeled > 0:
            if await self.ai.retrain():
                LOGGER.info("AI retrained after %d automatic labels", labeled)

    async def cmc_market(self, session):
        now = time.monotonic()
        if not COINMARKETCAP_API_KEY.strip() or getattr(self, "_cmc_auth_failed", False):
            return {}
        if now >= getattr(self, "_cmc_next", 0):
            self._cmc_next = now + 3600
            try:
                async with session.get(
                    "https://pro-api.coinmarketcap.com/v1/cryptocurrency/listings/latest",
                    headers={"X-CMC_PRO_API_KEY": COINMARKETCAP_API_KEY.strip()},
                    params={"limit": 300, "convert": "USD", "sort": "volume_24h", "sort_dir": "desc"},
                    timeout=10, allow_redirects=False
                ) as r:
                    if r.status == 429:
                        wait = r.headers.get("Retry-After", "")
                        self._cmc_next = now + max(3600, int(wait) if wait.isdecimal() else 0)
                        self._cmc_pause = self._cmc_next
                    if r.status != 200:
                        LOGGER.warning("CMC listings HTTP %s, keeping exchange feeds", r.status)
                    else:
                        prices, duplicates = {}, set()
                        for row in (await r.json())["data"]:
                            try:
                                base = row["symbol"].upper()
                                if not base.isascii() or not base.isalnum():
                                    continue
                                sym = base + "USDT"
                                if sym in prices:
                                    duplicates.add(sym)
                                quote = row["quote"]["USD"]
                                price, volume = float(quote["price"]), float(quote["volume_24h"])
                                if 0 < price < float("inf") and 0 < volume < float("inf"):
                                    prices[sym] = (price, volume)
                            except (KeyError, ValueError, TypeError, AttributeError):
                                continue
                        for sym in duplicates:
                            prices.pop(sym, None)
                        if "BTCUSDT" in prices:
                            self._cmc_cache = prices
                            self._cmc_time = now
                            LOGGER.info("CMC market data ready: %d symbols", len(prices))
                        else:
                            LOGGER.warning("CMC listing missing unique BTC price")
            except Exception as exc:
                LOGGER.warning("CMC listings unavailable: %s", type(exc).__name__)
        if now - getattr(self, "_cmc_time", -10000) < 3900:
            return self._cmc_cache
        return {}

    def cmc_backup(self, market, now):
        if not market or now - getattr(self, "_verified_at", -100000) > 3600:
            return {}
        threshold = market["BTCUSDT"][0] * MIN_BTC_VOLUME
        return {s: market[s][1] for s in self._verified_symbols
                if s in market and market[s][1] >= threshold}

    async def paxg_volume(self, session):
        try:
            url = "https://api.bybit.com/v5/market/tickers"
            if not await bybit_limiter.acquire():
                raise RuntimeError("Bybit cooling down")
            async with session.get(url, params={"category":"spot", "symbol":"PAXGUSDT"}, timeout=10) as r:
                if r.status in (418, 429):
                    await _exchange_pause(bybit_limiter, r)
                if r.status == 200:
                    data = await r.json()
                    for row in data.get("result", {}).get("list", []):
                        if row.get("symbol") == "PAXGUSDT" and float(row["lastPrice"]) > 0:
                            volume = float(row["turnover24h"])
                            if 0 < volume < float("inf"):
                                LOGGER.info("PAXGUSDT loaded from Bybit spot")
                                return volume
        except Exception as exc:
            LOGGER.warning("Bybit PAXG unavailable: %s", type(exc).__name__)
        if time.monotonic() < getattr(self, "_cmc_pause", 0):
            return 0
        if not COINMARKETCAP_API_KEY or getattr(self, "_cmc_auth_failed", False):
            return 0
        try:
            headers = {"X-CMC_PRO_API_KEY": COINMARKETCAP_API_KEY.strip()}
            async with session.get(COINMARKETCAP_URL, headers=headers,
                                   params={"symbol":"PAXG","convert":"USD"}, timeout=15) as r:
                if r.status == 429:
                    wait = r.headers.get("Retry-After", "")
                    self._cmc_pause = time.monotonic() + max(3600, int(wait) if wait.isdecimal() else 0)
                    self._cmc_next = self._cmc_pause
                elif r.status in (401,403):
                    self._cmc_auth_failed = True
                    LOGGER.warning("CMC authorization failed. Check COINMARKETCAP_API_KEY before restart.")
                elif r.status == 200:
                    asset = (await r.json())["data"]["PAXG"]
                    if isinstance(asset,list):
                        asset = asset[0]
                    quote = asset["quote"]["USD"]
                    if float(quote["price"])>0:
                        return float(quote["volume_24h"])
                else:
                    LOGGER.warning("CMC HTTP %s", r.status)
        except Exception as exc:
            LOGGER.warning("PAXG quote unavailable: %s", type(exc).__name__)
        return 0

    async def get_symbols(self, session):
        now = time.time()
        if now - self.symbol_cache["last_update"] > 300 or not self.symbol_cache["symbols"]:
            syms = []
            vols = {}
            
            # === ۱. گرفتن کریپتوها از Binance Futures ===
            if await binance_limiter.acquire():
                try:
                    url = BINANCE_FUTURES_TICKER_URL
                    async with session.get(url, timeout=15) as r:
                        if r.status == 200:
                            data = await r.json()
                            btc_p = next((float(x["lastPrice"]) for x in data if x.get("symbol") == "BTCUSDT"), 60000)
                            min_vol_usdt = MIN_BTC_VOLUME * btc_p

                            for x in data:
                                sym = x["symbol"]
                                # فقط کریپتوهای USDT
                                if not sym.endswith("USDT"):
                                    continue

                                qv = float(x.get("quoteVolume", 0))
                                if qv >= min_vol_usdt:
                                    syms.append(sym)
                                    vols[sym] = qv
                            LOGGER.info("{} crypto symbols loaded from Binance (24h vol > {} BTC = {:,.0f} USDT).".format(
                                len(syms), MIN_BTC_VOLUME, min_vol_usdt))
                        elif r.status in (418, 429):
                            await _exchange_pause(binance_limiter, r)
                        else:
                            LOGGER.error("Failed to fetch Binance 24hr ticker: HTTP {}".format(r.status))
                except Exception as e:
                    LOGGER.error("Binance symbol fetch error: " + str(e))

            # === ۱.ب) Fallback: اگر Binance بلاک بود، از Bybit ===
            if not syms and await bybit_limiter.acquire():
                try:
                    bybit_url = os.getenv("BYBIT_TICKERS_URL", "https://api.bybit.com/v5/market/tickers?category=linear")
                    async with session.get(bybit_url, timeout=15) as r:
                        if r.status in (418, 429):
                            await _exchange_pause(bybit_limiter, r)
                        if r.status == 200:
                            data = await r.json()
                            items = data.get("result", {}).get("list", [])
                            btc_p = next((float(x["lastPrice"]) for x in items if x.get("symbol") == "BTCUSDT"), 60000)
                            min_vol_usdt = MIN_BTC_VOLUME * btc_p
                            for x in items:
                                sym = x.get("symbol", "")
                                if not sym.endswith("USDT"):
                                    continue
                                qv = float(x.get("turnover24h", 0) or 0)
                                if qv >= min_vol_usdt:
                                    syms.append(sym)
                                    vols[sym] = qv
                            LOGGER.info("{} crypto symbols loaded from Bybit fallback (24h vol > {} BTC = {:,.0f} USDT).".format(
                                len(syms), MIN_BTC_VOLUME, min_vol_usdt))
                        else:
                            LOGGER.error("Bybit ticker fallback failed: HTTP {}".format(r.status))
                except Exception as e:
                    LOGGER.error("Bybit symbol fallback error: " + str(e))

            # === ۱.ج) Fallback دوم: اگر Bybit هم نشد، از OKX ===
            if not syms and await okx_limiter.acquire():
                try:
                    okx_url = os.getenv("OKX_TICKERS_URL", "https://www.okx.com/api/v5/market/tickers?instType=SWAP")
                    async with session.get(okx_url, timeout=15) as r:
                        if r.status in (418, 429):
                            await _exchange_pause(okx_limiter, r)
                        if r.status == 200:
                            data = await r.json()
                            items = data.get("data", [])
                            btc_p = next((float(x["last"]) for x in items if x.get("instId") == "BTC-USDT-SWAP"), 60000)
                            min_vol_usdt = MIN_BTC_VOLUME * btc_p
                            for x in items:
                                inst = x.get("instId", "")
                                if not inst.endswith("-USDT-SWAP"):
                                    continue
                                sym = inst.replace("-USDT-SWAP", "USDT")
                                try:
                                    qv = float(x.get("volCcy24h", 0) or 0) * float(x.get("last", 0) or 0)
                                except Exception:
                                    qv = 0.0
                                if qv >= min_vol_usdt:
                                    syms.append(sym)
                                    vols[sym] = qv
                            LOGGER.info("{} crypto symbols loaded from OKX fallback (24h vol > {} BTC = {:,.0f} USDT).".format(
                                len(syms), MIN_BTC_VOLUME, min_vol_usdt))
                        else:
                            LOGGER.error("OKX ticker fallback failed: HTTP {}".format(r.status))
                except Exception as e:
                    LOGGER.error("OKX symbol fallback error: " + str(e))

            if not syms:
                vols = await _reserve_tickers(session)
                syms = list(vols)
            market = await self.cmc_market(session)
            if syms:
                self._verified_symbols = tuple(dict.fromkeys(syms))
                self._verified_at = now
            else:
                vols = self.cmc_backup(market, now)
                syms = list(vols)
                if syms:
                    LOGGER.info("CMC backup selected %d recent exchange symbols", len(syms))
            if market:
                count = len(set(syms).intersection(market))
                self.tg.cmc_status = f"CoinMarketCap | {count} نماد مشترک | BTC ${market['BTCUSDT'][0]:,.0f}"
            else:
                self.tg.cmc_status = "CoinMarketCap | داده در دسترس نیست"
            # Prefer an exchange quote. CMC is optional and only used as fallback.
            if "PAXGUSDT" not in syms:
                volume = await self.paxg_volume(session)
                if volume > 0:
                    syms.append("PAXGUSDT")
                    vols["PAXGUSDT"] = volume

            self.symbol_cache = {"symbols": syms, "last_update": now, "volumes": vols}
            LOGGER.info("Total symbols loaded: {} (Crypto + PAXG Gold)".format(len(syms)))
            if syms:
                LOGGER.info("Symbols: {}".format(", ".join(syms[:10]) + ("..." if len(syms) > 10 else "")))
        
        return self.symbol_cache["symbols"]
    async def update_btc(self, session):
        self.btc_context = None
        try:
            k4h = await fetch_klines(session, "BTCUSDT", "4h")
            if k4h:
                H = [float(k[2]) for k in k4h[:-1]]
                L = [float(k[3]) for k in k4h[:-1]]
                ph, pl = find_pivots(H, L)
                self.btc_trend = self.btc_context = dow_trend(ph, pl)
            k15 = await fetch_klines(session, "BTCUSDT", "15m")
            if k15 and len(k15) >= 2:
                change = abs(float(k15[-2][4]) - float(k15[-2][1])) / float(k15[-2][1]) * 100
                if change >= 1.5:
                    self.btc_pause_until = time.time() + 1800
                    LOGGER.warning("BTC Volatility Spike {:.1f}% — 30m pause.".format(change))
        except Exception as e:
            LOGGER.error("BTC update: " + str(e))

    async def process_signal(self, session, symbol, interval, signal, h4_trend="NEUTRAL", h1_trend="NEUTRAL", h1_ob=[], h1_fvg=[], h1_liq=[]):
        
        # Deduplication: cooldown per symbol+direction (from .env, default 240 min)
        now = time.time()
        last_sent = getattr(self, "_last_signal_time", {})
        dedup_key = "{}_{}".format(symbol, signal["direction"])
        cooldown_sec = SIGNAL_COOLDOWN_MINUTES * 60
        if dedup_key in last_sent and (now - last_sent[dedup_key]) < cooldown_sec:
            LOGGER.info("Skipping {} {}: signal sent {}min ago (cooldown {}min)".format(
                symbol, signal["direction"], int((now - last_sent[dedup_key]) / 60), SIGNAL_COOLDOWN_MINUTES))
            return

        # Persistent dedup via DB - survives restarts and duplicate deploys
        try:
            _dd = await db_execute(
                "SELECT (julianday('now') - julianday(timestamp)) * 1440.0 FROM signal_history WHERE symbol = ? AND direction = ? AND instr(alert_id, '_TL_')=0 ORDER BY id DESC LIMIT 1",
                (symbol, signal["direction"]))
            if _dd and _dd[0][0] is not None and _dd[0][0] < SIGNAL_COOLDOWN_MINUTES:
                LOGGER.info("Skipping {} {}: DB signal sent {:.0f}min ago (cooldown {}min)".format(
                    symbol, signal["direction"], _dd[0][0], SIGNAL_COOLDOWN_MINUTES))
                return
        except Exception as _e:
            LOGGER.error("Dedup DB check error: " + str(_e))

        # ⛔ News blackout: no signals around FOMC / manual major events
        _blk, _blk_ev = (False, None) if signal.get("tl_relaxed") else news_blackout_active()
        if _blk:
            LOGGER.info("Skipping {} {}: news blackout active (event {})".format(
                symbol, signal["direction"], _blk_ev))
            return

        # 📰 News sentiment (CryptoPanic) - cached per symbol, used by block filter AND AI boost
        _ratio, _votes = None, 0
        if not signal.get("tl_relaxed") and (NEWS_SENTIMENT_FILTER or NEWS_AI_SCORE) and CRYPTOPANIC_API_KEY:
            try:
                if not hasattr(self, "_news_cache"):
                    self._news_cache = {}
                _nc = self._news_cache.get(symbol)
                if _nc and (now - _nc[0]) < NEWS_CACHE_MINUTES * 60:
                    _ratio, _votes = _nc[1], _nc[2]
                else:
                    _ratio, _votes = await fetch_news_sentiment(session, symbol)
                    self._news_cache[symbol] = (now, _ratio, _votes)
                if _ratio is not None and NEWS_SENTIMENT_FILTER:
                    if signal["direction"] == "LONG" and (1.0 - _ratio) >= NEWS_BLOCK_RATIO:
                        LOGGER.info("Skipping {} LONG: bearish news {:.0%} ({} votes)".format(symbol, 1.0 - _ratio, _votes))
                        return
                    if signal["direction"] == "SHORT" and _ratio >= NEWS_BLOCK_RATIO:
                        LOGGER.info("Skipping {} SHORT: bullish news {:.0%} ({} votes)".format(symbol, _ratio, _votes))
                        return
            except Exception as _ne:
                LOGGER.error("News filter error: " + str(_ne))
        
        # Check daily signal limit
        if MAX_DAILY_SIGNALS > 0 and self._daily_signals_count >= MAX_DAILY_SIGNALS:
            LOGGER.info("Daily signal limit reached ({}/{}). Skipping {}.".format(
                self._daily_signals_count, MAX_DAILY_SIGNALS, symbol))
            return
        bids, asks, ob_source = await fetch_order_book(session, symbol)
        ob = OrderBookAnalyzer.analyze(bids, asks, signal["entry_price"], signal["stop_loss"])
        ob["source"] = ob_source or "failed"

        # ============ ADVANCED OB FILTERS | فیلترهای پیشرفته سفارشات ============
        _dir_long = signal["direction"] == "LONG"

        # 🎭 Feature 4: Spoof detection - walls that vanish between scans
        if not hasattr(self, "_ob_walls_hist"):
            self._ob_walls_hist = {}
        if not hasattr(self, "_ob_spoof_until"):
            self._ob_spoof_until = {}   # symbol_side -> time until which walls are distrusted
        _hist = self._ob_walls_hist.get(symbol)
        _now_t = time.time()
        if OB_SPOOF_FILTER and _hist:
            for _side, _wall_key, _cur in (("bid", "bid_wall", ob["bid_wall"]), ("ask", "ask_wall", ob["ask_wall"])):
                _prev = _hist.get(_wall_key, {})
                # previous big wall at similar price disappeared now => spoof
                if _prev.get("mult", 0) >= OB_WALL_MIN_MULT and _cur.get("mult", 0) < OB_WALL_MIN_MULT \
                        and abs(_prev.get("price", 0) - _cur.get("price", 0)) / max(_prev.get("price", 1), 1) < 0.005:
                    self._ob_spoof_until["{}_{}".format(symbol, _side)] = _now_t + 1800  # 30 min distrust
                    LOGGER.warning("SPOOF detected {}: {} wall x{:.0f} vanished - distrusting {} walls 30min".format(
                        symbol, _side, _prev["mult"], _side))
        self._ob_walls_hist[symbol] = {"bid_wall": ob["bid_wall"], "ask_wall": ob["ask_wall"], "ts": _now_t}

        # 🧱 Feature 1: Wall filter - big opposing wall nearby blocks the signal
        if OB_WALL_FILTER:
            _blocking = ob["ask_wall"] if _dir_long else ob["bid_wall"]
            _side = "ask" if _dir_long else "bid"
            _spoofed = _now_t < self._ob_spoof_until.get("{}_{}".format(symbol, _side), 0)
            if _blocking["mult"] >= OB_WALL_MIN_MULT and _blocking["dist_pct"] <= OB_WALL_BLOCK_PCT:
                if _spoofed:
                    LOGGER.info("Wall block SKIPPED {} ({} wall recently spoofed - likely fake)".format(symbol, _side))
                else:
                    LOGGER.warning("WALL BLOCK {} {}: {} wall x{:.0f} at {:.3f}% away".format(
                        symbol, signal["direction"], _side, _blocking["mult"], _blocking["dist_pct"]))
                    return

        # 📐 Feature 2: Band trap - near layers oppose far layers (fake pressure)
        if OB_BAND_TRAP_FILTER:
            _near, _far = ob.get("imb5", 0), ob.get("imb20", 0)
            if (_dir_long and _near < -0.10 and _far > 0.10) or (not _dir_long and _near > 0.10 and _far < -0.10):
                LOGGER.warning("BAND TRAP {} {}: near={:.2f} vs far={:.2f} - fake pressure, blocked".format(
                    symbol, signal["direction"], _near, _far))
                return

        # 📈 Feature 3: OB momentum - sustained opposing pressure blocks signal
        if not hasattr(self, "_ob_imb_hist"):
            self._ob_imb_hist = {}
        _imbs = self._ob_imb_hist.setdefault(symbol, [])
        _imbs.append(ob["imbalance"])
        self._ob_imb_hist[symbol] = _imbs[-10:]
        if OB_MOMENTUM_FILTER and len(_imbs) >= OB_MOMENTUM_SAMPLES:
            _avg_imb = sum(_imbs[-OB_MOMENTUM_SAMPLES:]) / OB_MOMENTUM_SAMPLES
            if (_dir_long and _avg_imb < -OB_MOMENTUM_MIN) or (not _dir_long and _avg_imb > OB_MOMENTUM_MIN):
                LOGGER.warning("OB MOMENTUM BLOCK {} {}: sustained opposing pressure avg={:.2f}".format(
                    symbol, signal["direction"], _avg_imb))
                return

        ob_valid, ob_reason = validate_order_book(ob, signal["direction"], symbol)
        ob_conf = ob_confidence_score(ob, signal["direction"])

        if not ob_valid:
            LOGGER.warning("OB REJECTED {}: {}".format(symbol, ob_reason))
            if "spread" in ob_reason:
                await db_execute("UPDATE bot_stats SET value = value + 1 WHERE key = 'spread_rejected'")
            else:
                await db_execute("UPDATE bot_stats SET value = value + 1 WHERE key = 'ob_rejected'")
            return

        LOGGER.info("OB ACCEPTED {} from {}: conf={:.2f}, imb={:.2f}".format(symbol, ob_source, ob_conf, ob['imbalance']))
        
        # Filter: allowed strategies only (عدد 1/2/3 یا نام استراتژی — هر دو قبول می‌شود)
        if ALLOWED_STRATEGIES:
            signal_strategies = signal.get("strategy", "").split(" + ")
            _strategy_map = {"1": "RSI+DMI Breakout", "2": "Candle Setup", "3": "HH/LL Breakout"}
            _allowed = set()
            for _s in ALLOWED_STRATEGIES:
                _allowed.add(_strategy_map.get(_s, _s))
            if not any(s in _allowed for s in signal_strategies):
                LOGGER.info("Strategy filter rejected {}: {} not in allowed list".format(
                    symbol, signal.get("strategy", "")))
                return

        ob_quality_passed, ob_quality_reason, ob_quality_score = ob_quality_filter(
            ob, signal["direction"], symbol, signal["entry_price"]
        )

        if not ob_quality_passed:
            LOGGER.warning("OB QUALITY FILTER REJECTED {}: {}".format(symbol, ob_quality_reason))
            if "quality_score" in ob_quality_reason:
                await db_execute("UPDATE bot_stats SET value = value + 1 WHERE key = 'ob_quality_rejected'")
            elif "depth" in ob_quality_reason:
                await db_execute("UPDATE bot_stats SET value = value + 1 WHERE key = 'ob_depth_rejected'")
            elif "stop_hunt" in ob_quality_reason:
                await db_execute("UPDATE bot_stats SET value = value + 1 WHERE key = 'ob_stop_hunt_rejected'")
            elif "slippage" in ob_quality_reason:
                await db_execute("UPDATE bot_stats SET value = value + 1 WHERE key = 'ob_slippage_rejected'")
            else:
                await db_execute("UPDATE bot_stats SET value = value + 1 WHERE key = 'ob_quality_rejected'")
            return

        LOGGER.info("OB QUALITY PASSED {}: score={:.2f}, reason={}".format(symbol, ob_quality_score, ob_quality_reason))

        features = {
            "rsi": signal["rsi"], "spread_pct": ob["spread_pct"],
            "vol_ratio": signal["vol_ratio"], "lower_wick_ratio": signal["lower_wick_ratio"],
            "upper_wick_ratio": signal["upper_wick_ratio"], "trend_code": signal["trend_code"],
            "adx": signal["adx"], "plus_di": signal["plus_di"], "minus_di": signal["minus_di"],
            "price_to_sma7_ratio": signal["price_to_sma7_ratio"], "atr_pct": signal["atr_pct"],
            "orderbook_imbalance": ob["imbalance"]
        }

        # MTF Confluence Adjustment
        mtf_adjustment, mtf_reasons = check_mtf_confluence(
            signal["direction"], h4_trend, h1_trend, h1_ob, h1_fvg, h1_liq, signal["entry_price"]
        )

        mask = strategy_mask(signal["strategy"], book=bool(signal.get("book")))
        btc = getattr(self, "btc_context", None)
        features.update(zip(CONTEXT, context_values(mask, btc, h1_trend, h4_trend)))
        base_prob = await self.ai.predict(features)

        # 📊 Feature 3: News sentiment boost/penalty on AI score
        news_adjustment = 0.0
        if NEWS_AI_SCORE and _ratio is not None:
            if signal["direction"] == "LONG":
                if _ratio >= NEWS_BLOCK_RATIO:
                    news_adjustment = NEWS_AI_BOOST          # خبرها مثبت → تقویت لانگ
                elif (1.0 - _ratio) >= NEWS_BLOCK_RATIO:
                    news_adjustment = -NEWS_AI_BOOST         # خبرها منفی → جریمه لانگ
            else:
                if (1.0 - _ratio) >= NEWS_BLOCK_RATIO:
                    news_adjustment = NEWS_AI_BOOST          # خبرها منفی → تقویت شارت
                elif _ratio >= NEWS_BLOCK_RATIO:
                    news_adjustment = -NEWS_AI_BOOST         # خبرها مثبت → جریمه شارت
            if news_adjustment != 0.0:
                LOGGER.info("News AI adjustment {} {}: {:+.1%} (bull ratio {:.0%}, {} votes)".format(
                    symbol, signal["direction"], news_adjustment, _ratio, _votes))

        prob = min(1.0, max(0.0, base_prob + mtf_adjustment + news_adjustment))
        conf_label = self.ai.confidence_label(prob)
        
        # Filter: minimum AI confidence
        # AI filter only applies when the model is actually trained
        # (untrained model always returns 0.50 and would block everything)
        if prob < MIN_AI_CONFIDENCE and (self.ai.is_trained or AI_FILTER_UNTRAINED):
            LOGGER.info("AI confidence too low for {}: {:.1%} < {:.1%} (min required{})".format(
                symbol, prob, MIN_AI_CONFIDENCE, "" if self.ai.is_trained else " — untrained AI"))
            return
        if not self.ai.is_trained and not AI_FILTER_UNTRAINED:
            LOGGER.info("AI not trained yet ({}). Skipping AI confidence filter for {}.".format(
                "need {} feedbacks".format(self.ai.min_samples), symbol))
        
        # 🎯 فیلتر عبور RSI (خرید: رد شدن از ۳۲ به بالا یا شکست ۷۰ — فروش برعکس)
        _rsi = signal.get("rsi", 50)
        _rsi_prev = signal.get("rsi_prev", _rsi)
        if signal["direction"] == "LONG":
            if RSI_LONG_CROSS > 0:
                _cross = _rsi_prev <= RSI_LONG_CROSS < _rsi
                _break = RSI_LONG_BREAK > 0 and _rsi_prev <= RSI_LONG_BREAK < _rsi
                if not (_cross or _break):
                    LOGGER.info("RSI cross rejected LONG {}: RSI {:.1f}->{:.1f} (need cross>{} or break>{})".format(
                        symbol, _rsi_prev, _rsi, RSI_LONG_CROSS, RSI_LONG_BREAK))
                    return
            elif MIN_RSI_LONG > 0 and _rsi < MIN_RSI_LONG:
                LOGGER.info("RSI filter rejected LONG {}: RSI {:.1f} < {:.1f}".format(symbol, _rsi, MIN_RSI_LONG))
                return
        if signal["direction"] == "SHORT":
            if RSI_SHORT_CROSS > 0:
                _cross = _rsi_prev >= RSI_SHORT_CROSS > _rsi
                _break = RSI_SHORT_BREAK > 0 and _rsi_prev >= RSI_SHORT_BREAK > _rsi
                if not (_cross or _break):
                    LOGGER.info("RSI cross rejected SHORT {}: RSI {:.1f}->{:.1f}".format(symbol, _rsi_prev, _rsi))
                    return
            elif MAX_RSI_SHORT > 0 and _rsi > MAX_RSI_SHORT:
                LOGGER.info("RSI filter rejected SHORT {}: RSI {:.1f} > {:.1f}".format(symbol, _rsi, MAX_RSI_SHORT))
                return
        
        # Filter: minimum ADX
        if MIN_ADX > 0 and signal["adx"] < MIN_ADX:
            LOGGER.info("ADX filter rejected {}: ADX {:.1f} < {:.1f}".format(
                symbol, signal["adx"], MIN_ADX))
            return
        

        if mtf_reasons:
            LOGGER.info("MTF {}: {} | Adjustment: {:+.2f}".format(symbol, ", ".join(mtf_reasons), mtf_adjustment))

        if prob < MIN_AI_SEND_PROB and self.ai.is_trained:
            LOGGER.info("AI rejected {} (base: {:.2f}, mtf: {:+.2f}, final: {:.2f} — {})".format(
                symbol, base_prob, mtf_adjustment, prob, conf_label))
            return

        gemini_result = None
        if self.chart_analyzer.client:
            try:
                chart_rows = await fetch_klines(session, symbol, interval)
                df = klines_to_df(chart_rows[:-1] if chart_rows and signal.get("book") else chart_rows)
                if df is not None and not df.empty:
                    chart_bytes = ChartGenerator.generate_chart_image(df, symbol, signal)
                    gemini_result = await self.chart_analyzer.analyze_chart_image(chart_bytes)
                    if gemini_result:
                        await db_execute(
                            "INSERT INTO gemini_analysis (symbol, pattern_detected, signal, confidence_score, analysis_summary) VALUES (?,?,?,?,?)",
                            (symbol, gemini_result.get("pattern_detected"), gemini_result.get("signal"),
                             gemini_result.get("confidence_score"), gemini_result.get("analysis_summary"))
                        )
                        gemini_signal = gemini_result.get("signal", "NEUTRAL")
                        gemini_conf = gemini_result.get("confidence_score", 0)
                        if gemini_signal != "NEUTRAL" and gemini_signal != signal["direction"] and gemini_conf >= 70:
                            LOGGER.info("Gemini REJECTED {}: Gemini says {} (conf: {}), we have {}".format(symbol, gemini_signal, gemini_conf, signal['direction']))
                            return
                        LOGGER.info("Gemini APPROVED {}: {} (conf: {})".format(symbol, gemini_signal, gemini_conf))
            except Exception as e:
                LOGGER.error("Gemini chart analysis failed for {}: {}".format(symbol, str(e)))

        alert_id = "{}_{}_{}".format(symbol, interval, int(time.time()))

        # Use the same stable key in both tables.
        cols = "symbol, rsi, spread_pct, vol_ratio, lower_wick_ratio, upper_wick_ratio, trend_code, adx, plus_di, minus_di, price_to_sma7_ratio, atr_pct, orderbook_imbalance"
        vals = (symbol, features["rsi"], features["spread_pct"], features["vol_ratio"], features["lower_wick_ratio"],
                features["upper_wick_ratio"], features["trend_code"], features["adx"], features["plus_di"],
                features["minus_di"], features["price_to_sma7_ratio"], features["atr_pct"], features["orderbook_imbalance"])
        cols += ",strategy_mask,btc4,tf1,tf4"
        vals += (mask, btc, h1_trend, h4_trend)
        await db_execute(f"INSERT INTO trade_features (training_v1,alert_id,{cols}) VALUES (1,?{',?'*len(vals)})", (alert_id,) + vals)

        await db_execute(
            "INSERT INTO signal_history (alert_id, symbol, interval, direction, strategy, entry_price, stop_loss, tp1, tp2, tp3, sl_percent, rsi, adx, trend, ai_prob, ai_confidence, ob_imbalance, ob_slippage, ob_stop_hunt, ob_iceberg_bids, ob_iceberg_asks, ob_quality_score, ob_rejection_reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (alert_id, symbol, interval, signal["direction"], signal["strategy"], signal["entry_price"], signal["stop_loss"], signal["tp1"], signal["tp2"], signal["tp3"], signal["sl_percent"], signal["rsi"], signal["adx"], signal["trend"], prob, conf_label, ob["imbalance"], ob["slippage"], ob["stop_hunt_risk"], ob["iceberg_bids"], ob["iceberg_asks"], ob_quality_score, ob_quality_reason)
        )
        await db_execute("UPDATE bot_stats SET value = value + 1 WHERE key = 'total_signals'")
        
        # Increment daily counter
        self._daily_signals_count += 1
        self._sent_signals_today.add(symbol)
        LOGGER.info("Daily signals: {}/{}".format(self._daily_signals_count, MAX_DAILY_SIGNALS if MAX_DAILY_SIGNALS > 0 else "unlimited"))

        LOGGER.info("SIGNAL SENT: {} | Strategy: {} | AI: {:.1%} (base: {:.1%}, mtf: {:+.1%}) | 4H: {} | 1H: {} | OB: {:.2f} | Quality: {:.2f} | Features recorded.".format(symbol, signal["strategy"], prob, base_prob if "base_prob" in dir() else prob, mtf_adjustment if "mtf_adjustment" in dir() else 0, h4_trend, h1_trend, ob_conf, ob_quality_score))
        
        # Record signal time for deduplication
        if not hasattr(self, "_last_signal_time"):
            self._last_signal_time = {}
        self._last_signal_time["{}_{}".format(symbol, signal["direction"])] = time.time()

        delivered = await self.tg.notify_signal(signal, symbol, interval, prob, conf_label, ob, self.btc_trend, alert_id, gemini_result, ob_conf, ob_quality_reason)
        return delivered is not None  # ✅ سیگنال با موفقیت ارسال شد — برای جلوگیری از تکراری بین تایم‌فریم‌ها

    async def send_book(self, symbol, sig, ts, one=None, four=None):
        """One notification per setup candle and direction. No AI or depth verdict."""
        key = f"{symbol}_TL_{ts}_{sig['direction']}"
        if self.book_sent.get(symbol) == key:
            return
        if await db_execute("SELECT 1 FROM signal_history WHERE alert_id=?", (key,)):
            self.book_sent[symbol] = key
            return
        text = (f"📐 *Trendline Book* | 15m\n`{symbol}` {sig['direction']}\n"
                f"{sig['strategy']}\nEntry {sig['entry_price']:.9g}" + tl.summary(sig))
        keys = InlineKeyboardMarkup([[
            InlineKeyboardButton("✅ Good", callback_data="good|" + key),
            InlineKeyboardButton("❌ Bad", callback_data="bad|" + key)
        ]])
        delivered = await self.tg.send(text, reply_markup=keys)
        if delivered is None:
            return
        self.book_sent[symbol] = key
        self.paper.record(symbol, sig, ts)
        LOGGER.info("Book signal delivered: %s", key)
        # Keep history and feature rows paired. Unmeasured OB/AI fields stay NULL.
        await db_execute(
            "INSERT INTO trade_features (training_v1,alert_id,strategy_mask,btc4,tf1,tf4,symbol,rsi,spread_pct,vol_ratio,lower_wick_ratio,"
            "upper_wick_ratio,trend_code,adx,plus_di,minus_di,price_to_sma7_ratio,atr_pct) "
            "VALUES (1,?,8,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (key, getattr(self, "btc_context", None), one, four, symbol, sig["rsi"], None, sig["vol_ratio"], sig["lower_wick_ratio"],
             sig["upper_wick_ratio"], sig["trend_code"], sig["adx"], sig["plus_di"],
             sig["minus_di"], sig["price_to_sma7_ratio"], sig["atr_pct"]))
        await db_execute(
            "INSERT INTO signal_history (alert_id,symbol,interval,direction,strategy,entry_price,"
            "stop_loss,tp1,tp2,tp3,sl_percent,rsi,adx,trend) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (key, symbol, "15m", sig["direction"], sig["strategy"], sig["entry_price"],
             sig["stop_loss"], sig["tp1"], sig["tp2"], sig["tp3"], sig["sl_percent"],
             sig["rsi"], sig["adx"], sig["trend"]))
        await db_execute("UPDATE bot_stats SET value=value+1 WHERE key='total_signals'")

    async def scanner_loop(self):
        async with aiohttp.ClientSession() as session:
            await self.update_btc(session)
            symbols = await self.get_symbols(session)
            btc_counter = 0

            while True:
                try:
                    btc_counter += 1
                    
                    # Reset daily signal counter
                    today = time.strftime("%Y-%m-%d")
                    if today != self._last_signal_date:
                        self._daily_signals_count = 0
                        self._sent_signals_today = set()
                        self._last_signal_date = today
                        LOGGER.info("New day - signal counter reset to 0")
                    if btc_counter >= 15:
                        await self.update_btc(session)
                        btc_counter = 0

                    book_only = tl.enabled("BOOK_ONLY", "1") and tl.enabled("ENABLED", "1")
                    btc_paused = time.time() < self.btc_pause_until
                    if btc_paused and not book_only:
                        await asyncio.sleep(5)
                        continue

                    # 🚀 Two-tier smart scanner: top-volume coins every cycle, rest every SCAN_SLOW_EVERY cycles
                    self._scan_cycle = getattr(self, "_scan_cycle", 0) + 1
                    _vols_map = self.symbol_cache.get("volumes", {})
                    _sorted_syms = sorted(symbols, key=lambda s: _vols_map.get(s, 0), reverse=True)
                    _fast_set = set(_sorted_syms[:SCAN_FAST_TOP_N])
                    _slow_cycle = (self._scan_cycle % SCAN_SLOW_EVERY == 0)
                    if _slow_cycle:
                        LOGGER.info("Scan cycle {}: FULL scan (fast {} + slow {})".format(
                            self._scan_cycle, len(_fast_set), len(symbols) - len(_fast_set)))

                    for symbol in symbols:
                        # دوباره چک کن که فقط کریپتو و طلا باشد
                        if not (symbol.endswith("USDT") or symbol.endswith("BUSD") or symbol in GOLD_SYMBOLS):
                            LOGGER.debug("Skipping non-crypto/gold: {}".format(symbol))
                            continue

                        # رد کردن سهم‌ها و کالاهای غیرکریپتو — فقط کریپتو سیگنال بدهد
                        _base = symbol.replace("USDT", "").replace("BUSD", "")
                        if _base in NON_CRYPTO_SYMBOLS:
                            LOGGER.debug("Skipping non-crypto stock/commodity: {}".format(symbol))
                            continue

                        # فقط کوین‌های مجاز (ALLOWED_COINS) — اگر خالی باشد همه مجازند
                        if ALLOWED_COINS and _base not in ALLOWED_COINS:
                            LOGGER.debug("Skipping {}: not in allowed coins".format(symbol))
                            continue

                        # Slow-tier coins: only scanned on slow cycles
                        if symbol not in _fast_set and not _slow_cycle:
                            continue
                        
                        klines = k4h = k1h_data = None
                        if book_only:
                            klines = await fetch_klines(session, symbol, "15m")
                            if not klines:
                                continue
                            for note in self.paper.update(symbol, klines[:-1]):
                                await self.tg.send("📝 Paper | " + note)
                            setup = analyze_signal(klines, symbol, "15m", [], [], book_mode="only")
                            if setup:
                                k4h = await fetch_klines(session, symbol, "4h")
                                k1h_data = await fetch_klines(session, symbol, "1h")
                                await self.send_book(symbol, setup, int(klines[-2][0]),
                                    analyze_1h_structure(k1h_data)[0] if k1h_data else None,
                                    analyze_4h_direction(k4h)[0] if k4h else None)
                            if btc_paused:
                                continue

                        vol = self.symbol_cache.get("volumes", {}).get(symbol, 0)
                        if vol <= 0:
                            LOGGER.debug("Skipping {}: no volume data".format(symbol))
                            continue

                        k4h = k4h or await fetch_klines(session, symbol, "4h")
                        k1d = await fetch_klines(session, symbol, "1d")
                        htf_s, htf_r = htf_sr(k4h, k1d)

                        # ================= MTF PIPELINE =================
                        # 4H = primary bias, 1H = market structure, 15M = entry only.
                        interval = "15m"
                        if ALLOWED_TIMEFRAMES and interval not in ALLOWED_TIMEFRAMES:
                            LOGGER.debug("15m entry disabled by ALLOWED_TIMEFRAMES for {}".format(symbol))
                            continue
                        k4h_data = k4h
                        k1h_data = k1h_data or await fetch_klines(session, symbol, "1h")
                        if klines is None:
                            klines = await fetch_klines(session, symbol, "15m")
                        if not k4h_data or not k1h_data or not klines:
                            continue
                        if not book_only:
                            for note in self.paper.update(symbol, klines[:-1]):
                                await self.tg.send("📝 Paper | " + note)
                        h4_trend, h4_levels, h4_ob = analyze_4h_direction(k4h_data)
                        h1_trend, h1_breaks, h1_fvg, h1_liq, h1_ob = analyze_1h_structure(k1h_data)
                        # Support/resistance for the 15m candle uses 4H + 1H structure.
                        h1_h = [float(k[2]) for k in k1h_data[:-1]]; h1_l = [float(k[3]) for k in k1h_data[:-1]]
                        h1_ph, h1_pl = find_pivots(h1_h, h1_l)
                        sr_support = htf_s + [x[1] for x in h1_pl[-5:]]
                        sr_resistance = htf_r + [x[1] for x in h1_ph[-5:]]
                        sig = analyze_signal(klines, symbol, "15m", sr_support, sr_resistance,
                                             h4_trend, h1_trend, h1_ob, h1_fvg, h1_liq, MAX_SL_PERCENT, self.paper,
                                             book_mode="skip" if book_only else None)
                        if not sig:
                            continue

                        # BTC macro filter remains an additional market-wide veto.
                        if not sig.get("tl_relaxed") and FILTER_BTC_TREND and symbol != "BTCUSDT":
                            _btc_ex = symbol.replace("USDT", "").replace("BUSD", "")
                            if _btc_ex not in BTC_TREND_EXCEPTIONS:
                                if sig["direction"] == "LONG" and self.btc_trend == "BEARISH":
                                    continue
                                if sig["direction"] == "SHORT" and self.btc_trend == "BULLISH":
                                    continue

                        # Candle lock + persistent alert id: same 15m candle cannot create another signal.
                        ts_rounded = int(klines[-2][0])
                        alert_id = "{}_15m_{}_{}".format(symbol, ts_rounded, sig['direction'])
                        exists = await db_execute("SELECT 1 FROM signal_history WHERE alert_id = ?", (alert_id,))
                        if exists:
                            continue
                        if DUPLICATE_CANDLE_LOCK:
                            _recent = await db_execute(
                                "SELECT 1 FROM signal_history WHERE symbol=? AND direction=? AND interval='15m' AND instr(alert_id, '_TL_')=0 AND timestamp >= datetime('now','-15 minutes') LIMIT 1",
                                (symbol, sig['direction']))
                            if _recent:
                                continue

                        _sent = await self.process_signal(session, symbol, "15m", sig, h4_trend, h1_trend, h1_ob, h1_fvg, h1_liq)
                        if _sent and sig.get("book"):
                            self.paper.record(symbol, sig, ts_rounded)
                        await asyncio.sleep(0.02)

                    symbols = await self.get_symbols(session)

                    # ⚠️ Feature 4: Telegram warning before major news events
                    if NEWS_ALERT_ENABLED:
                        try:
                            _now_utc = datetime.now(timezone.utc)
                            if not hasattr(self, "_news_alerted"):
                                self._news_alerted = set()
                            _events = _parse_event_times(",".join(FOMC_DATES_2026))
                            if NEWS_MANUAL_EVENTS:
                                _events += _parse_event_times(NEWS_MANUAL_EVENTS)
                            for _ev in _events:
                                _mins = (_ev - _now_utc).total_seconds() / 60.0
                                _key = _ev.strftime("%Y%m%d%H%M")
                                if 0 < _mins <= NEWS_ALERT_BEFORE_MIN and _key not in self._news_alerted:
                                    self._news_alerted.add(_key)
                                    await self.tg.send(
                                        "⚠️ *News Alert | هشدار خبر مهم*\n\n"
                                        "Major event in ~{:.0f} min | رویداد مهم در ~{:.0f} دقیقه دیگر\n"
                                        "Time | زمان: `{}`\n\n"
                                        "ربات در پنجره خبر ساکت می‌شه — مراقب پوزیشن‌های باز باش!".format(
                                            _mins, _mins, _ev.strftime("%Y-%m-%d %H:%M UTC")))
                                    LOGGER.info("News alert sent for event {}".format(_key))
                        except Exception as _ae:
                            LOGGER.error("News alert error: " + str(_ae))

                    # 📊 Weekly Move Report: coins likely to move this week
                    if WEEKLY_REPORT_ENABLED:
                        try:
                            _nw = datetime.now(timezone.utc)
                            _wk = _nw.isocalendar()[:2]  # (year, week) - send once per week
                            if _nw.weekday() == WEEKLY_REPORT_DAY and _nw.hour == WEEKLY_REPORT_HOUR \
                                    and getattr(self, "_weekly_sent", None) != _wk:
                                self._weekly_sent = _wk
                                LOGGER.info("Building weekly report for {} symbols...".format(len(symbols)))
                                _ranked, _new, _stats = [], [], []
                                for _sym in symbols:
                                    try:
                                        _dk = await fetch_klines(session, _sym, "1d")
                                        if not _dk:
                                            continue
                                        _sc = weekly_move_score(_dk)
                                        if _sc:
                                            _ranked.append((_sym, _sc))
                                        # weekly stats: 7d change + volume inflow vs previous week
                                        _C = [float(k[4]) for k in _dk[:-1]]
                                        _V = [float(k[5]) for k in _dk[:-1]]
                                        if len(_C) >= 15:
                                            _ch7 = (_C[-1] / _C[-8] - 1) * 100
                                            _vw = sum(_V[-7:]) / 7
                                            _vp = sum(_V[-14:-7]) / 7
                                            _vflow = _vw / _vp if _vp > 0 else 1.0
                                            _stats.append((_sym, _ch7, _vflow))
                                        if 3 <= len(_C) < 45:
                                            _new.append((_sym, len(_C), (_C[-1] / _C[0] - 1) * 100))
                                    except Exception:
                                        pass
                                    await asyncio.sleep(0.3)  # gentle on API rate limits

                                _ranked.sort(key=lambda x: x[1]["score"], reverse=True)
                                _lines = ["📊 *Weekly Report | گزارش هفتگی*\n"]

                                # 🔥 بخش ۱: کوین‌های آماده حرکت — جدا شده به صعودی / نزولی
                                _top = _ranked[:WEEKLY_TOP_N]
                                if _top:
                                    def _fmt_coin(_sym, _sc):
                                        _bar = "🔥" if _sc["score"] >= 0.6 else ("⚡" if _sc["score"] >= 0.4 else "📊")
                                        _rs = " + ".join(_sc["reasons"]) if _sc["reasons"] else "—"
                                        return ("{} `{}` — {:.0%} | ATR {:.1f}% | Vol x{:.1f} | 7d {:+.1f}%\n"
                                                "   {}\n".format(_bar, _sym, _sc["score"], _sc["atr_pct"],
                                                                 _sc["vol_ratio"], _sc.get("ch7", 0.0), _rs))
                                    _ups = [(s, c) for s, c in _top if c.get("direction") == "UP"]
                                    _downs = [(s, c) for s, c in _top if c.get("direction") == "DOWN"]
                                    _neuts = [(s, c) for s, c in _top if c.get("direction") not in ("UP", "DOWN")]
                                    if _ups:
                                        _lines.append("🚀 *Ready to pump | آماده صعود:*\n")
                                        for _sym, _sc in _ups:
                                            _lines.append(_fmt_coin(_sym, _sc))
                                    if _downs:
                                        _lines.append("🔻 *Ready to dump | آماده نزول:*\n")
                                        for _sym, _sc in _downs:
                                            _lines.append(_fmt_coin(_sym, _sc))
                                    if _neuts:
                                        _lines.append("➖ *Direction unclear | جهت نامشخص:*\n")
                                        for _sym, _sc in _neuts:
                                            _lines.append(_fmt_coin(_sym, _sc))

                                # 🆕 بخش ۲: کوین‌های جدید
                                if _new:
                                    _lines.append("🆕 *New coins | کوین‌های جدید:*\n")
                                    for _sym, _age, _ch in sorted(_new, key=lambda x: -abs(x[2]))[:5]:
                                        _lines.append("`{}` — {} days old | {} روزه | {:+.1f}%\n".format(_sym, _age, _age, _ch))

                                # 💰 بخش ۳: ورود حجم = نشانه حرکت آینده (آینده‌نگر)
                                if _stats:
                                    _vf = sorted(_stats, key=lambda x: -x[2])[:5]
                                    _vf = [x for x in _vf if x[2] >= 1.3]
                                    if _vf:
                                        _lines.append("💰 *Volume inflow - move coming | ورود حجم، حرکت در راه:*")
                                        for _sym, _ch, _v in _vf:
                                            _lines.append("`{}` Vol x{:.1f} | حجم {:+.0f}% رشد کرده".format(_sym, _v, (_v - 1) * 100))

                                # 📰 بخش ۶: خبرهای داغ (اگر CryptoPanic فعال باشه)
                                if CRYPTOPANIC_API_KEY and _top:
                                    try:
                                        _news_lines = []
                                        for _sym, _ in _top[:3]:
                                            _cr = _sym.replace("USDT", "")
                                            _url = "https://cryptopanic.com/api/free/v1/posts/?auth_token={}&currencies={}&filter=hot".format(
                                                CRYPTOPANIC_API_KEY, _cr)
                                            async with session.get(_url, timeout=aiohttp.ClientTimeout(total=8)) as _r:
                                                if _r.status == 200:
                                                    _res = (await _r.json()).get("results") or []
                                                    if _res:
                                                        _news_lines.append("`{}`: {}".format(_sym, (_res[0].get("title") or "")[:90]))
                                    except Exception as _ne2:
                                        LOGGER.error("Weekly news error: " + str(_ne2))
                                    if _news_lines:
                                        _lines.append("\n📰 *Hot news | خبرهای داغ:*")
                                        _lines += _news_lines

                                if len(_lines) > 2:
                                    await self.tg.send("\n".join(_lines))
                                    LOGGER.info("Weekly report sent: {} movers, {} new, {} stats".format(len(_top), len(_new), len(_stats)))
                        except Exception as _we:
                            LOGGER.error("Weekly report error: " + str(_we))

                    await asyncio.sleep(self.check_interval)
                except Exception as e:
                    LOGGER.error("Scanner: " + str(e))
                    await asyncio.sleep(15)

# ==========================================================
# 11. Web & Entry
# ==========================================================
async def health(request):
    return web.Response(text="Signal Bot Running", status=200)

async def main():
    app = web.Application()
    app.router.add_get("/", health)
    app.router.add_get("/health", health)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()

    bot = SignalBot()
    await bot.start()
    await bot.scanner_loop()

if __name__ == "__main__":
    asyncio.run(main())
