"""SQLite-backed persistence for video metadata."""

import datetime as dt
import sqlite3
from contextlib import closing
from pathlib import Path

from ai_transcriber.models import Video, VideoStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id                TEXT PRIMARY KEY,
    original_filename TEXT NOT NULL,
    source_path       TEXT NOT NULL,
    audio_path        TEXT NOT NULL,
    duration_s        REAL,
    language          TEXT NOT NULL,
    status            TEXT NOT NULL,
    created_at        TEXT NOT NULL
);
"""


class VideoRepository:
    """Stores and retrieves `Video` rows in a local SQLite database.

    A short-lived connection is opened per operation so the repository is safe to use
    from FastAPI's request threadpool without sharing a connection across threads.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path

    def initialize(self) -> None:
        """Create the database file and schema if they do not exist yet."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.executescript(_SCHEMA)
            connection.commit()

    def add(self, video: Video) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                "INSERT INTO videos (id, original_filename, source_path, audio_path,"
                " duration_s, language, status, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    video.id,
                    video.original_filename,
                    video.source_path,
                    video.audio_path,
                    video.duration_s,
                    video.language,
                    video.status.value,
                    video.created_at.isoformat(),
                ),
            )
            connection.commit()

    def get(self, video_id: str) -> Video | None:
        with closing(self._connect()) as connection:
            row = connection.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
        return _row_to_video(row) if row is not None else None

    def list_all(self) -> list[Video]:
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT * FROM videos ORDER BY created_at DESC").fetchall()
        return [_row_to_video(row) for row in rows]

    def set_status(self, video_id: str, status: VideoStatus) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                "UPDATE videos SET status = ? WHERE id = ?", (status.value, video_id)
            )
            connection.commit()

    def delete(self, video_id: str) -> None:
        with closing(self._connect()) as connection:
            connection.execute("DELETE FROM videos WHERE id = ?", (video_id,))
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._db_path)
        connection.row_factory = sqlite3.Row
        return connection


def _row_to_video(row: sqlite3.Row) -> Video:
    return Video(
        id=row["id"],
        original_filename=row["original_filename"],
        source_path=row["source_path"],
        audio_path=row["audio_path"],
        duration_s=row["duration_s"],
        language=row["language"],
        status=VideoStatus(row["status"]),
        created_at=dt.datetime.fromisoformat(row["created_at"]),
    )
