"""
Database package -- selects the storage backend.

Every caller writes `from app.database import db` and then calls add_alert(),
is_blacklisted(), get_recent_notifications() and so on. Both backends implement
that same surface with the same return shapes, so which one is live is decided
HERE and nowhere else -- main.py, alert_engine.py, pipeline.py and
notification_service.py are all unchanged by the switch.

Set DB_BACKEND=postgres to go back to the Postgres layer in db.py.
"""
import sys

from app.config import settings

if settings.DB_BACKEND == "postgres":
    from app.database import db as _backend
else:
    from app.database import mongo_db as _backend

# Bind the chosen backend as `db` for `from app.database import db`, and also
# register it under the submodule path so a direct `import app.database.db`
# cannot quietly pull in the OTHER backend and split writes across two stores.
db = _backend
sys.modules[__name__ + ".db"] = _backend

__all__ = ["db"]
