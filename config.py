import os
from pathlib import Path
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


APP_NAME = os.getenv("APP_NAME", "NavyAI")

APP_ENV = os.getenv("APP_ENV", "development")

MODEL_NAME = os.getenv("MODEL_NAME")

MODEL_TEMPERATURE = float(
    os.getenv("MODEL_TEMPERATURE", "0.2")
)