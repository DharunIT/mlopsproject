import json
import os
from pathlib import Path

from backend.config import EXPERIMENTS_DIR, MONGO_DB_NAME, MONGO_URI

# Local JSON Store Fallback
LOCAL_DB_FILE = EXPERIMENTS_DIR / "db_store.json"

def _load_local_db():
    if not LOCAL_DB_FILE.exists():
        return {"experiments": [], "models": [], "predictions": []}
    try:
        with open(LOCAL_DB_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"experiments": [], "models": [], "predictions": []}

def _save_local_db(data):
    with open(LOCAL_DB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

class DatabaseManager:
    def __init__(self):
        self.use_mongo = False
        try:
            from pymongo import MongoClient
            self.client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=1000)
            # Test connection
            self.client.admin.command('ping')
            self.db = self.client[MONGO_DB_NAME]
            self.use_mongo = True
            print("Connected to MongoDB successfully.")
        except Exception:
            print("MongoDB unavailable. Falling back to local JSON persistence.")
            self.use_mongo = False

    def save_experiment(self, exp_data):
        if self.use_mongo:
            self.db.experiments.insert_one(exp_data.copy())
        else:
            db = _load_local_db()
            db["experiments"].append(exp_data)
            _save_local_db(db)

    def get_experiments(self):
        if self.use_mongo:
            exps = list(self.db.experiments.find({}, {"_id": 0}))
            return exps
        else:
            db = _load_local_db()
            return db.get("experiments", [])

    def save_model_metadata(self, model_info):
        if self.use_mongo:
            self.db.models.insert_one(model_info.copy())
        else:
            db = _load_local_db()
            db["models"].append(model_info)
            _save_local_db(db)

    def get_latest_model_metadata(self):
        if self.use_mongo:
            return self.db.models.find_one({}, sort=[("timestamp", -1)], projection={"_id": 0})
        else:
            db = _load_local_db()
            models = db.get("models", [])
            return models[-1] if models else None

db_manager = DatabaseManager()
