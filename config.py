"""Central configuration for FindMate AI."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# --- Storage -------------------------------------------------------------
# 数据与图片的存放根目录。默认在源码目录下，可用环境变量指向外部/持久化存储，
# 迁移时只需复制整个目录并在新实例上设置相同的 FINDMATE_STORAGE_ROOT。
STORAGE_ROOT = Path(os.getenv("FINDMATE_STORAGE_ROOT", str(BASE_DIR))).expanduser().resolve()
DATA_DIR = STORAGE_ROOT / "data"
UPLOAD_DIR = STORAGE_ROOT / "uploads"
DB_PATH = DATA_DIR / "findmate.db"

# 备份目录与保留份数（默认每日一份，最多保留 7 份，超出后删除最旧的一份）。
BACKUP_DIR = Path(os.getenv("FINDMATE_BACKUP_DIR", str(STORAGE_ROOT / "backups"))).expanduser().resolve()
BACKUP_KEEP = 7

# 已结案报告的数据保留期（天）。超过该天数的结案记录可被清理或匿名化。
RETENTION_DAYS = int(os.getenv("FINDMATE_RETENTION_DAYS", "90"))

APP_NAME = "FindMate AI"
APP_TAGLINE = "Intelligent Lost & Found Matching"

# --- AI / matching -------------------------------------------------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Matches below this *semantic* similarity are never stored or shown,
# regardless of category/location. Keeps metadata from rescuing unrelated items.
MIN_SEMANTIC_SIMILARITY = 0.30
DEFAULT_THRESHOLD = 0.60          # default user-configurable display threshold
HIGH_CONFIDENCE = 0.75
MEDIUM_CONFIDENCE = 0.60

# Metadata bonuses are small, additive, and bounded (see ai/matcher.py).
CATEGORY_BONUS = 0.05
LOCATION_BONUS = 0.04

# --- Validation ----------------------------------------------------------
CATEGORIES = [
    "Electronics", "Wallets & Bags", "Keys", "Clothing & Accessories",
    "Documents & Cards", "Jewelry", "Pets", "Books & Stationery",
    "Sports & Toys", "Other",
]
MAX_NAME_LEN = 80
MAX_DESC_LEN = 1000
MAX_LOCATION_LEN = 120
MIN_DESC_LEN = 10
ALLOWED_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
MAX_IMAGE_MB = 5
