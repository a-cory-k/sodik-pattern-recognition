from sqlalchemy import event, inspect, text
from sqlmodel import Session, SQLModel, create_engine

from app.config import DATABASE_URL

# timeout=30: how long a connection waits on a lock before raising
# "database is locked", instead of sqlite3's default ~5s -- batch predict
# fires several requests in quick succession (especially with the fast YOLO
# detector), and each predict does its own write, so some collision under
# concurrent load is normal, not a bug to route around per-request.
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False, "timeout": 30})


@event.listens_for(engine, "connect")
def _set_sqlite_pragmas(dbapi_connection, _record):
    # WAL lets readers proceed while a write is in progress (default
    # journal mode blocks all readers during a write), which is the other
    # half of fixing "database is locked" under concurrent predict requests.
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=30000")
    cursor.close()

# SQLModel.metadata.create_all only creates missing tables, never adds columns
# to ones that already exist on disk. List any columns new model fields
# introduced since the db file was first created here, so existing data
# survives across schema changes instead of requiring a wipe.
_COLUMN_ADDITIONS: dict[str, dict[str, str]] = {
    "images": {
        "video_name": "VARCHAR",
        "frame_index": "INTEGER",
    },
    "users": {
        "has_completed_tutorial": "BOOLEAN DEFAULT 0",
    },
    "annotations": {
        "all_scores": "JSON",
    },
}


def _migrate_add_missing_columns() -> None:
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table, additions in _COLUMN_ADDITIONS.items():
            if table not in existing_tables:
                continue
            existing_columns = {col["name"] for col in inspector.get_columns(table)}
            for column, sql_type in additions.items():
                if column not in existing_columns:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))


def init_db() -> None:
    SQLModel.metadata.create_all(engine)
    _migrate_add_missing_columns()


def get_session():
    with Session(engine) as session:
        yield session
