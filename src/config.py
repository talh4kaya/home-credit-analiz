import os
from dotenv import load_dotenv

load_dotenv()

# PostgreSQL Bağlantı Bilgileri
DB_URI = os.getenv("DB_URI")

# Dosya Yolları
RAW_DATA_PATH = "data/application_train.csv"
MODEL_OUTPUT_PATH = "models/lgbm_v1.bin"

# Model Parametreleri
TARGET = "target"
FOLDS = 5
SEED = 42