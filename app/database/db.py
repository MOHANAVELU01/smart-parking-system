"""
Database layer using PostgreSQL.

CONNECTION HANDLING
-------------------
The connection is established lazily and re-established on failure. An earlier
version opened it once at import and never retried, which failed two ways that
were both invisible at runtime:

  - Postgres unreachable at startup -> _conn stayed None FOREVER. Every write
    silently returned 0, so the system detected vehicles and drew overlays
    normally while persisting nothing at all. Alerts and notifications simply
    never appeared, with no error anywhere.
  - Connection lost later (restart, disk-full, idle timeout) -> every later
    execute raised. From a web request that surfaced as a 500, but the alert
    engine runs inside a ThreadPoolExecutor whose Futures nobody inspects, so
    those exceptions vanished completely.

Both now reconnect on the next call and log loudly when they cannot, so a
database problem presents as a database problem rather than as missing alerts.
"""
import psycopg2
from psycopg2.extras import RealDictCursor
import threading
import time
import logging
from app.config import settings
import json

logger = logging.getLogger("db")

_lock = threading.Lock()
_conn = None
_last_connect_attempt = 0.0
_RECONNECT_COOLDOWN = 5.0    # don't hammer a down server on every frame


def get_connection():
    try:
        conn = psycopg2.connect(settings.DATABASE_URL)
        conn.autocommit = True
        return conn
    except Exception as e:
        logger.error("Failed to connect to Postgres: %s", e)
        return None


def _ensure_conn():
    """Return a live connection, reconnecting if needed. Caller holds _lock."""
    global _conn, _last_connect_attempt

    if _conn is not None and _conn.closed == 0:
        return _conn

    now = time.time()
    if now - _last_connect_attempt < _RECONNECT_COOLDOWN:
        return None              # backing off; a later call will retry
    _last_connect_attempt = now

    _conn = get_connection()
    if _conn is not None:
        logger.info("Postgres connection (re)established")
    return _conn


def _drop_conn():
    """Discard an errored connection so the next call reconnects."""
    global _conn
    try:
        if _conn is not None:
            _conn.close()
    except Exception:
        pass
    _conn = None


def _execute(query, params, mode):
    """Run one statement, reconnecting once if the connection went away.

    mode: "fetch" -> list of dict rows, "commit" -> rowcount, "insert" -> new id.
    """
    default = [] if mode == "fetch" else 0

    with _lock:
        for attempt in (1, 2):
            conn = _ensure_conn()
            if conn is None:
                logger.warning("No database connection; dropped query: %s ...",
                               " ".join(query.split()[:3]))
                return default
            try:
                factory = RealDictCursor if mode == "fetch" else None
                with conn.cursor(cursor_factory=factory) as cur:
                    sql = query
                    if mode == "insert" and "RETURNING id" not in sql:
                        sql += " RETURNING id"
                    if params:
                        cur.execute(sql, params)
                    else:
                        cur.execute(sql)

                    if mode == "fetch":
                        try:
                            return cur.fetchall()
                        except psycopg2.ProgrammingError:
                            return []        # statement returned no result set
                    if mode == "commit":
                        return cur.rowcount
                    res = cur.fetchone()
                    return res[0] if res else 0

            except (psycopg2.OperationalError, psycopg2.InterfaceError) as e:
                # Connection-level failure: drop it and retry once on a fresh one.
                # A full disk shows up here too (Postgres refuses writes), which
                # is worth logging rather than silently losing the alert.
                logger.warning("Database connection problem (%s); reconnecting", e)
                _drop_conn()
                if attempt == 2:
                    logger.error("Query failed after reconnect: %s", e)
                    return default
            except Exception as e:
                # Statement-level error (bad SQL, constraint violation). Retrying
                # will not help, and it must not be silent -- this is exactly the
                # class of failure that used to vanish inside the alert executor.
                logger.exception("Database query failed: %s | query=%s", e, query)
                return default
    return default


def _exec_fetch(query, params=None):
    return _execute(query, params, "fetch")


def _exec_commit(query, params=None):
    return _execute(query, params, "commit")


def _exec_insert(query, params=None):
    return _execute(query, params, "insert")

def init_db():
    if not _conn: return
    _exec_commit("""
    CREATE TABLE IF NOT EXISTS vehicle_events (
        id SERIAL PRIMARY KEY,
        cam_id TEXT NOT NULL,
        track_id INTEGER NOT NULL,
        event_type TEXT NOT NULL,
        vehicle_type TEXT,
        timestamp DOUBLE PRECISION NOT NULL
    );

    CREATE TABLE IF NOT EXISTS slot_status_log (
        id SERIAL PRIMARY KEY,
        cam_id TEXT NOT NULL,
        slot_id TEXT NOT NULL,
        occupied INTEGER NOT NULL,
        vehicle_type TEXT,
        timestamp DOUBLE PRECISION NOT NULL
    );

    CREATE TABLE IF NOT EXISTS blacklist_vehicles (
        id SERIAL PRIMARY KEY,
        vehicle_number TEXT NOT NULL,
        vehicle_type TEXT,
        driver_name TEXT,
        reason TEXT,
        photo_filenames TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'active',
        created_at DOUBLE PRECISION NOT NULL,
        created_by TEXT
    );

    CREATE TABLE IF NOT EXISTS blacklist_requests (
        id SERIAL PRIMARY KEY,
        vehicle_number TEXT NOT NULL,
        driver_name TEXT,
        reason TEXT,
        photo_filename TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        created_at DOUBLE PRECISION NOT NULL,
        created_by TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS alerts (
        id SERIAL PRIMARY KEY,
        alert_type TEXT NOT NULL,
        cam_id TEXT,
        vehicle_number TEXT,
        vehicle_type TEXT,
        message TEXT NOT NULL,
        severity TEXT NOT NULL DEFAULT 'warning',
        snapshot_filename TEXT,
        status TEXT NOT NULL DEFAULT 'open',
        created_at DOUBLE PRECISION NOT NULL
    );

    CREATE TABLE IF NOT EXISTS misparking_logs (
        id SERIAL PRIMARY KEY,
        cam_id TEXT NOT NULL,
        vehicle_number TEXT,
        vehicle_type TEXT,
        misparking_type TEXT NOT NULL,
        snapshot_filename TEXT,
        slot_id TEXT,
        status TEXT NOT NULL DEFAULT 'recorded',
        timestamp DOUBLE PRECISION NOT NULL
    );

    CREATE TABLE IF NOT EXISTS camera_logs (
        id SERIAL PRIMARY KEY,
        cam_id TEXT NOT NULL,
        event_type TEXT NOT NULL,
        message TEXT,
        timestamp DOUBLE PRECISION NOT NULL
    );

    CREATE TABLE IF NOT EXISTS detection_logs (
        id SERIAL PRIMARY KEY,
        cam_id TEXT NOT NULL,
        track_id INTEGER NOT NULL,
        vehicle_type TEXT,
        confidence DOUBLE PRECISION,
        timestamp DOUBLE PRECISION NOT NULL
    );

    CREATE TABLE IF NOT EXISTS notification_logs (
        id SERIAL PRIMARY KEY,
        type TEXT NOT NULL,
        message TEXT NOT NULL,
        is_read INTEGER NOT NULL DEFAULT 0,
        link TEXT,
        timestamp DOUBLE PRECISION NOT NULL
    );

    CREATE TABLE IF NOT EXISTS user_credentials (
        username TEXT PRIMARY KEY,
        password_hash TEXT,
        email TEXT,
        updated_at DOUBLE PRECISION NOT NULL
    );

    CREATE TABLE IF NOT EXISTS user_messages (
        id SERIAL PRIMARY KEY,
        sender_username TEXT NOT NULL,
        sender_role TEXT NOT NULL,
        message TEXT NOT NULL,
        admin_reply TEXT,
        reply_timestamp DOUBLE PRECISION,
        status TEXT NOT NULL DEFAULT 'pending',
        timestamp DOUBLE PRECISION NOT NULL
    );
    """)

    # CREATE TABLE IF NOT EXISTS is a no-op on a database created before
    # slot_id existed, so add it separately for those. Safe to re-run.
    _exec_commit("ALTER TABLE misparking_logs ADD COLUMN IF NOT EXISTS slot_id TEXT;")
    # The Add Blacklist form has always required a reason but there was nowhere
    # to put it, so it was collected and discarded.
    _exec_commit("ALTER TABLE blacklist_vehicles ADD COLUMN IF NOT EXISTS reason TEXT;")

# VEHICLE EVENTS
def log_vehicle_event(cam_id, track_id, event_type, vehicle_type):
    _exec_insert(
        "INSERT INTO vehicle_events (cam_id, track_id, event_type, vehicle_type, timestamp) VALUES (%s, %s, %s, %s, %s)",
        (cam_id, track_id, event_type, vehicle_type, time.time())
    )

def get_recent_events(limit=50):
    return _exec_fetch("SELECT * FROM vehicle_events ORDER BY timestamp DESC LIMIT %s", (limit,))

def get_totals():
    rows = _exec_fetch("SELECT event_type, COUNT(*) as cnt FROM vehicle_events GROUP BY event_type")
    data = {r["event_type"]: r["cnt"] for r in rows}
    return {"total_entries": data.get("entry", 0), "total_exits": data.get("exit", 0)}

# BLACKLIST
def add_blacklist_entry(vehicle_number, vehicle_type, driver_name, photo_filenames, created_by, reason=None):
    return _exec_insert(
        "INSERT INTO blacklist_vehicles (vehicle_number, vehicle_type, driver_name, reason, photo_filenames, status, created_at, created_by) VALUES (%s, %s, %s, %s, %s, 'active', %s, %s)",
        (vehicle_number.strip().upper(), vehicle_type, driver_name, reason, json.dumps(photo_filenames), time.time(), created_by)
    )

def get_all_blacklist_entries(include_removed=False):
    rows = _exec_fetch("SELECT * FROM blacklist_vehicles ORDER BY created_at DESC") if include_removed else _exec_fetch("SELECT * FROM blacklist_vehicles WHERE status = 'active' ORDER BY created_at DESC")
    for r in rows: r["photo_filenames"] = json.loads(r["photo_filenames"])
    return rows

def get_blacklist_entry(entry_id):
    rows = _exec_fetch("SELECT * FROM blacklist_vehicles WHERE id = %s", (entry_id,))
    if not rows: return None
    rows[0]["photo_filenames"] = json.loads(rows[0]["photo_filenames"])
    return rows[0]

def is_blacklisted(vehicle_number: str) -> dict | None:
    rows = _exec_fetch("SELECT * FROM blacklist_vehicles WHERE vehicle_number = %s AND status = 'active'", (vehicle_number.strip().upper(),))
    if not rows: return None
    rows[0]["photo_filenames"] = json.loads(rows[0]["photo_filenames"])
    return rows[0]

def remove_blacklist_entry(entry_id) -> bool:
    return _exec_commit("UPDATE blacklist_vehicles SET status = 'removed' WHERE id = %s AND status = 'active'", (entry_id,)) > 0

def search_blacklist(query: str) -> list[dict]:
    p = f"%{query.strip().upper()}%"
    rows = _exec_fetch("SELECT * FROM blacklist_vehicles WHERE status = 'active' AND (vehicle_number LIKE %s OR UPPER(driver_name) LIKE %s) ORDER BY created_at DESC", (p, p))
    for r in rows: r["photo_filenames"] = json.loads(r["photo_filenames"])
    return rows

# BLACKLIST REQUESTS
def add_blacklist_request(vehicle_number, driver_name, reason, photo_filename, created_by):
    return _exec_insert(
        "INSERT INTO blacklist_requests (vehicle_number, driver_name, reason, photo_filename, status, created_at, created_by) VALUES (%s, %s, %s, %s, 'pending', %s, %s)",
        (vehicle_number.strip().upper(), driver_name, reason, photo_filename, time.time(), created_by)
    )

def get_blacklist_request(request_id):
    rows = _exec_fetch("SELECT * FROM blacklist_requests WHERE id = %s", (request_id,))
    return rows[0] if rows else None

def get_blacklist_requests(status=None):
    if status: return _exec_fetch("SELECT * FROM blacklist_requests WHERE status = %s ORDER BY created_at DESC", (status,))
    return _exec_fetch("SELECT * FROM blacklist_requests ORDER BY created_at DESC")

def update_blacklist_request_status(request_id, status):
    return _exec_commit("UPDATE blacklist_requests SET status = %s WHERE id = %s", (status, request_id)) > 0

# ALERTS
def add_alert(alert_type, message, cam_id=None, vehicle_number=None, vehicle_type=None, severity="warning", snapshot_filename=None):
    return _exec_insert(
        "INSERT INTO alerts (alert_type, cam_id, vehicle_number, vehicle_type, message, severity, snapshot_filename, status, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s, 'open', %s)",
        (alert_type, cam_id, vehicle_number, vehicle_type, message, severity, snapshot_filename, time.time())
    )

def get_alerts(alert_type=None, limit=200, start_time=None, end_time=None, plate=None):
    query, params = "SELECT * FROM alerts WHERE 1=1", []
    if alert_type: query += " AND alert_type = %s"; params.append(alert_type)
    if start_time: query += " AND created_at >= %s"; params.append(start_time)
    if end_time: query += " AND created_at <= %s"; params.append(end_time)
    if plate: query += " AND vehicle_number LIKE %s"; params.append(f"%{plate.strip().upper()}%")
    query += " ORDER BY created_at DESC LIMIT %s"; params.append(limit)
    return _exec_fetch(query, tuple(params))

def get_alert_counts() -> dict:
    rows = _exec_fetch("SELECT alert_type, COUNT(*) as cnt FROM alerts WHERE status = 'open' GROUP BY alert_type")
    return {r["alert_type"]: r["cnt"] for r in rows}

def acknowledge_alert(alert_id) -> bool:
    return _exec_commit("UPDATE alerts SET status = 'acknowledged' WHERE id = %s AND status = 'open'", (alert_id,)) > 0

# MISPARKING
def add_misparking_log(cam_id, misparking_type, vehicle_number=None, vehicle_type=None, snapshot_filename=None, slot_id=None):
    return _exec_insert(
        "INSERT INTO misparking_logs (cam_id, vehicle_number, vehicle_type, misparking_type, snapshot_filename, slot_id, timestamp) VALUES (%s, %s, %s, %s, %s, %s, %s)",
        (cam_id, vehicle_number, vehicle_type, misparking_type, snapshot_filename, slot_id, time.time())
    )

def get_misparking_logs(limit=200):
    return _exec_fetch("SELECT * FROM misparking_logs ORDER BY timestamp DESC LIMIT %s", (limit,))

# NOTIFICATIONS
def add_notification(type_str, message, link=None):
    return _exec_insert(
        "INSERT INTO notification_logs (type, message, link, timestamp) VALUES (%s, %s, %s, %s)",
        (type_str, message, link, time.time())
    )

def get_unread_notifications():
    return _exec_fetch("SELECT * FROM notification_logs WHERE is_read = 0 ORDER BY timestamp DESC")

def get_recent_notifications(limit=50):
    return _exec_fetch("SELECT * FROM notification_logs ORDER BY timestamp DESC LIMIT %s", (limit,))

def mark_notification_read(notif_id):
    return _exec_commit("UPDATE notification_logs SET is_read = 1 WHERE id = %s", (notif_id,)) > 0

# USER CREDENTIALS & RECOVERY EMAIL
def save_user_credentials(username: str, email: str = None, password_hash: str = None) -> bool:
    rows = _exec_fetch("SELECT * FROM user_credentials WHERE username = %s", (username,))
    now = time.time()
    if rows:
        curr_email = email if email is not None else rows[0].get("email")
        curr_hash = password_hash if password_hash is not None else rows[0].get("password_hash")
        return _exec_commit(
            "UPDATE user_credentials SET email = %s, password_hash = %s, updated_at = %s WHERE username = %s",
            (curr_email, curr_hash, now, username)
        ) > 0
    else:
        return _exec_insert(
            "INSERT INTO user_credentials (username, email, password_hash, updated_at) VALUES (%s, %s, %s, %s)",
            (username, email or "", password_hash or "", now)
        ) is not None

def get_user_credentials(username: str = None):
    if username:
        rows = _exec_fetch("SELECT * FROM user_credentials WHERE username = %s", (username,))
        return rows[0] if rows else None
    return _exec_fetch("SELECT * FROM user_credentials")

# USER MESSAGES (Blacklist Request Message Box)
def add_user_message(sender_username: str, sender_role: str, message: str, photo: str = None):
    full_msg = message if not photo else f"{message} [Snapshot: /media/blacklist_photos/{photo}]"
    return _exec_insert(
        "INSERT INTO user_messages (sender_username, sender_role, message, status, timestamp) VALUES (%s, %s, %s, 'pending', %s)",
        (sender_username, sender_role, full_msg, time.time())
    )

def get_user_messages(username: str = None, limit: int = 50):
    if username:
        return _exec_fetch(
            "SELECT * FROM user_messages WHERE sender_username = %s ORDER BY timestamp DESC LIMIT %s",
            (username, limit)
        )
    return _exec_fetch("SELECT * FROM user_messages ORDER BY timestamp DESC LIMIT %s", (limit,))

def reply_user_message(msg_id: int, admin_reply: str) -> bool:
    return _exec_commit(
        "UPDATE user_messages SET admin_reply = %s, reply_timestamp = %s, status = 'replied' WHERE id = %s",
        (admin_reply, time.time(), msg_id)
    ) > 0