import os
from pathlib import Path

from sqlalchemy.orm import DeclarativeBase

from wayfinder.artifacts import ArtifactStore
from wayfinder.store import WayfinderStore

DATABASE_PATH = Path(
    os.getenv("WAYFINDER_DB_PATH", str(Path(__file__).resolve().parent.parent / "data" / "wayfinder.sqlite3"))
)
store = WayfinderStore(DATABASE_PATH)
artifact_store = ArtifactStore(
    Path(
        os.getenv(
            "WAYFINDER_ARTIFACTS_PATH",
            str(DATABASE_PATH.parent / "artifacts"),
        )
    )
)
engine = store.engine
SessionLocal = store.SessionLocal


class Base(DeclarativeBase):
    pass


