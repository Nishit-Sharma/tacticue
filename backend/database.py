import os
from pathlib import Path

from sqlalchemy.orm import DeclarativeBase

from wayfinder.store import WayfinderStore

DATABASE_PATH = Path(
    os.getenv("WAYFINDER_DB_PATH", str(Path(__file__).resolve().parent.parent / "data" / "wayfinder.sqlite3"))
)
store = WayfinderStore(DATABASE_PATH)
engine = store.engine
SessionLocal = store.SessionLocal


class Base(DeclarativeBase):
    pass


