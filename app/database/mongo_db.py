"""
MongoDB Atlas backend.

Exposes EXACTLY the same function names, arguments and return shapes as the
Postgres layer in db.py, so nothing else in the project changes: main.py,
alert_engine.py and the templates keep calling add_alert(), is_blacklisted(),
get_recent_notifications() and friends without knowing what is underneath.

Two details are load-bearing for that compatibility:

  INTEGER IDS. Mongo's natural key is a 12-byte ObjectId, but this app puts ids
  straight into URLs and templates (/api/blacklist/request/<id>/accept,
  "request_id:{id}"). A counters collection issues sequential integers so those
  keep working, and every document stores it as "id" -- callers never see
  _id at all.

  PHOTO LISTS. Postgres stored photo_filenames as a JSON string that callers
  json.loads() themselves. Mongo stores real arrays, so this layer hands back a
  plain list and callers need no change -- but the field is normalised on read
  because documents written by an older build may hold either form.

Writes never raise. A cloud database is reachable over the internet, which
means it WILL be briefly unavailable; the detection pipeline must not die
because Atlas hiccuped. Failures are logged and return a falsy value, which the
API routes already check and report honestly to the user.
"""
import json
import logging
import threading
import time

from app.config import settings

logger = logging.getLogger("db")

_client = None
_db = None
_lock = threading.Lock()
_last_attempt = 0.0
_RECONNECT_COOLDOWN = 5.0


# --------------------------------------------------------------------------- #
# CONNECTION                                                                   #
# --------------------------------------------------------------------------- #
def get_connection():
    """Connect to Atlas, or return None. Never raises."""
    global _client, _db
    try:
        from pymongo import MongoClient
        uri = settings.MONGODB_URI
        if not uri:
            logger.error("MONGODB_URI is not set -- cannot reach the database")
            return None
        # serverSelectionTimeoutMS keeps a dead network from blocking the
        # detection pipeline for the driver's 30s default on every call.
        _client = MongoClient(
            uri,
            serverSelectionTimeoutMS=settings.MONGODB_TIMEOUT_MS,
            connectTimeoutMS=settings.MONGODB_TIMEOUT_MS,
            retryWrites=True,
            appname="parking-system",
        )
        _client.admin.command("ping")          # fail fast if unreachable
        _db = _client[settings.MONGODB_DATABASE]
        # Name the actual host: saying "Atlas" while pointed at localhost sent
        # the wrong signal about where the data was going.
        host = "Atlas" if "mongodb+srv" in uri else uri.split("@")[-1].rstrip("/")
        logger.info("MongoDB connected: %s (database: %s)",
                    host, settings.MONGODB_DATABASE)
        return _db
    except Exception as e:
        logger.error("Failed to connect to MongoDB: %s", e)
        _client, _db = None, None
        return None


def _get_db():
    """Live handle, reconnecting at most every _RECONNECT_COOLDOWN seconds."""
    global _last_attempt
    if _db is not None:
        return _db
    with _lock:
        if _db is not None:
            return _db
        now = time.time()
        if now - _last_attempt < _RECONNECT_COOLDOWN:
            return None
        _last_attempt = now
        return get_connection()


def _coll(name):
    d = _get_db()
    return d[name] if d is not None else None


def _next_id(name: str) -> int:
    """Sequential integer id, mimicking SQL AUTO_INCREMENT."""
    c = _coll("counters")
    if c is None:
        return 0
    doc = c.find_one_and_update(
        {"_id": name}, {"$inc": {"seq": 1}}, upsert=True, return_document=True)
    return int(doc["seq"]) if doc else 0


def _clean(doc):
    """Strip Mongo's _id and normalise fields callers expect."""
    if not doc:
        return doc
    doc.pop("_id", None)
    photos = doc.get("photo_filenames")
    if isinstance(photos, str):
        # Written by an older build that stored the JSON text.
        try:
            doc["photo_filenames"] = json.loads(photos)
        except Exception:
            doc["photo_filenames"] = []
    return doc


def _find(name, flt=None, sort=None, limit=0) -> list:
    c = _coll(name)
    if c is None:
        logger.warning("No database connection; dropped read from %s", name)
        return []
    try:
        cur = c.find(flt or {})
        if sort:
            cur = cur.sort(*sort)
        if limit:
            cur = cur.limit(limit)
        return [_clean(d) for d in cur]
    except Exception:
        logger.exception("Mongo read failed on %s", name)
        return []


def _insert(name, doc) -> int:
    c = _coll(name)
    if c is None:
        logger.warning("No database connection; dropped insert into %s", name)
        return 0
    try:
        doc["id"] = _next_id(name)
        if not doc["id"]:
            return 0
        c.insert_one(doc)
        return doc["id"]
    except Exception:
        logger.exception("Mongo insert failed on %s", name)
        return 0


def _update(name, flt, changes) -> int:
    c = _coll(name)
    if c is None:
        logger.warning("No database connection; dropped update on %s", name)
        return 0
    try:
        return c.update_many(flt, {"$set": changes}).modified_count
    except Exception:
        logger.exception("Mongo update failed on %s", name)
        return 0


# --------------------------------------------------------------------------- #
# SCHEMA                                                                       #
# --------------------------------------------------------------------------- #
def init_db():
    """Create the indexes the query patterns rely on. Safe to re-run."""
    d = _get_db()
    if d is None:
        logger.warning("init_db skipped -- database unreachable")
        return
    try:
        d.vehicle_events.create_index([("timestamp", -1)])
        d.blacklist_vehicles.create_index([("vehicle_number", 1), ("status", 1)])
        d.blacklist_vehicles.create_index([("created_at", -1)])
        d.blacklist_requests.create_index([("status", 1), ("created_at", -1)])
        d.alerts.create_index([("alert_type", 1), ("created_at", -1)])
        d.alerts.create_index([("status", 1)])
        d.misparking_logs.create_index([("timestamp", -1)])
        d.notification_logs.create_index([("is_read", 1), ("timestamp", -1)])
        logger.info("MongoDB indexes ensured")
    except Exception:
        logger.exception("Could not create MongoDB indexes")


# --------------------------------------------------------------------------- #
# VEHICLE EVENTS                                                               #
# --------------------------------------------------------------------------- #
def log_vehicle_event(cam_id, track_id, event_type, vehicle_type):
    return _insert("vehicle_events", {
        "cam_id": cam_id, "track_id": track_id, "event_type": event_type,
        "vehicle_type": vehicle_type, "timestamp": time.time()})


def get_recent_events(limit=50):
    return _find("vehicle_events", sort=("timestamp", -1), limit=limit)


def get_totals():
    c = _coll("vehicle_events")
    if c is None:
        return {"total_entries": 0, "total_exits": 0}
    try:
        rows = c.aggregate([{"$group": {"_id": "$event_type", "cnt": {"$sum": 1}}}])
        data = {r["_id"]: r["cnt"] for r in rows}
        return {"total_entries": data.get("entry", 0),
                "total_exits": data.get("exit", 0)}
    except Exception:
        logger.exception("Mongo aggregate failed on vehicle_events")
        return {"total_entries": 0, "total_exits": 0}


# --------------------------------------------------------------------------- #
# BLACKLIST                                                                    #
# --------------------------------------------------------------------------- #
def add_blacklist_entry(vehicle_number, vehicle_type, driver_name,
                        photo_filenames, created_by, reason=None):
    return _insert("blacklist_vehicles", {
        "vehicle_number": vehicle_number.strip().upper(),
        "vehicle_type": vehicle_type, "driver_name": driver_name,
        "reason": reason, "photo_filenames": list(photo_filenames or []),
        "status": "active", "created_at": time.time(), "created_by": created_by})


def get_all_blacklist_entries(include_removed=False):
    flt = {} if include_removed else {"status": "active"}
    return _find("blacklist_vehicles", flt, sort=("created_at", -1))


def get_blacklist_entry(entry_id):
    rows = _find("blacklist_vehicles", {"id": int(entry_id)})
    return rows[0] if rows else None


def is_blacklisted(vehicle_number: str):
    rows = _find("blacklist_vehicles",
                 {"vehicle_number": vehicle_number.strip().upper(),
                  "status": "active"})
    return rows[0] if rows else None


def remove_blacklist_entry(entry_id) -> bool:
    return _update("blacklist_vehicles",
                   {"id": int(entry_id), "status": "active"},
                   {"status": "removed"}) > 0


def search_blacklist(query: str) -> list:
    q = query.strip().upper()
    if not q:
        return get_all_blacklist_entries()
    # SQL used LIKE '%q%' on the plate and an upper-cased driver name; the
    # regex equivalent needs escaping so a user typing "." cannot match
    # everything, and needs the i flag to match driver names of any case.
    import re
    rx = re.escape(q)
    return _find("blacklist_vehicles", {
        "status": "active",
        "$or": [{"vehicle_number": {"$regex": rx}},
                {"driver_name": {"$regex": rx, "$options": "i"}}],
    }, sort=("created_at", -1))


# --------------------------------------------------------------------------- #
# BLACKLIST REQUESTS                                                           #
# --------------------------------------------------------------------------- #
def add_blacklist_request(vehicle_number, driver_name, reason,
                          photo_filename, created_by):
    return _insert("blacklist_requests", {
        "vehicle_number": vehicle_number.strip().upper(),
        "driver_name": driver_name, "reason": reason,
        "photo_filename": photo_filename, "status": "pending",
        "created_at": time.time(), "created_by": created_by})


def get_blacklist_request(request_id):
    rows = _find("blacklist_requests", {"id": int(request_id)})
    return rows[0] if rows else None


def get_blacklist_requests(status=None):
    flt = {"status": status} if status else {}
    return _find("blacklist_requests", flt, sort=("created_at", -1))


def update_blacklist_request_status(request_id, status) -> bool:
    return _update("blacklist_requests", {"id": int(request_id)},
                   {"status": status}) > 0


# --------------------------------------------------------------------------- #
# ALERTS                                                                       #
# --------------------------------------------------------------------------- #
def add_alert(alert_type, message, cam_id=None, vehicle_number=None,
              vehicle_type=None, severity="warning", snapshot_filename=None):
    return _insert("alerts", {
        "alert_type": alert_type, "cam_id": cam_id,
        "vehicle_number": vehicle_number, "vehicle_type": vehicle_type,
        "message": message, "severity": severity,
        "snapshot_filename": snapshot_filename, "status": "open",
        "created_at": time.time()})


def get_alerts(alert_type=None, limit=200, start_time=None, end_time=None,
               plate=None):
    flt = {}
    if alert_type:
        flt["alert_type"] = alert_type
    if start_time or end_time:
        rng = {}
        if start_time:
            rng["$gte"] = start_time
        if end_time:
            rng["$lte"] = end_time
        flt["created_at"] = rng
    if plate:
        import re
        flt["vehicle_number"] = {"$regex": re.escape(plate.strip().upper())}
    return _find("alerts", flt, sort=("created_at", -1), limit=limit)


def get_alert_counts() -> dict:
    c = _coll("alerts")
    if c is None:
        return {}
    try:
        rows = c.aggregate([{"$match": {"status": "open"}},
                            {"$group": {"_id": "$alert_type", "cnt": {"$sum": 1}}}])
        return {r["_id"]: r["cnt"] for r in rows}
    except Exception:
        logger.exception("Mongo aggregate failed on alerts")
        return {}


def acknowledge_alert(alert_id) -> bool:
    return _update("alerts", {"id": int(alert_id), "status": "open"},
                   {"status": "acknowledged"}) > 0


# --------------------------------------------------------------------------- #
# MISPARKING                                                                   #
# --------------------------------------------------------------------------- #
def add_misparking_log(cam_id, misparking_type, vehicle_number=None,
                       vehicle_type=None, snapshot_filename=None, slot_id=None):
    return _insert("misparking_logs", {
        "cam_id": cam_id, "vehicle_number": vehicle_number,
        "vehicle_type": vehicle_type, "misparking_type": misparking_type,
        "snapshot_filename": snapshot_filename, "slot_id": slot_id,
        "status": "recorded", "timestamp": time.time()})


def get_misparking_logs(limit=200):
    return _find("misparking_logs", sort=("timestamp", -1), limit=limit)


# --------------------------------------------------------------------------- #
# NOTIFICATIONS                                                                #
# --------------------------------------------------------------------------- #
def add_notification(type_str, message, link=None):
    return _insert("notification_logs", {
        "type": type_str, "message": message, "link": link,
        "is_read": 0, "timestamp": time.time()})


def get_unread_notifications():
    return _find("notification_logs", {"is_read": 0}, sort=("timestamp", -1))


def get_recent_notifications(limit=50):
    return _find("notification_logs", sort=("timestamp", -1), limit=limit)


def mark_notification_read(notif_id) -> bool:
    return _update("notification_logs", {"id": int(notif_id)},
                   {"is_read": 1}) > 0


# --------------------------------------------------------------------------- #
# USER <-> ADMIN MESSAGES (blacklist request box)                             #
# --------------------------------------------------------------------------- #
def add_message(from_username, from_display, text):
    """A user question to the admin. Starts unread and unreplied."""
    return _insert("messages", {
        "from_username": from_username, "from_display": from_display,
        "text": text, "reply": None, "replied_by": None, "replied_at": None,
        "status": "open", "admin_unread": 1, "user_unread": 0,
        "created_at": time.time()})


def get_messages(from_username=None, status=None, limit=200):
    flt = {}
    if from_username:
        flt["from_username"] = from_username
    if status:
        flt["status"] = status
    return _find("messages", flt, sort=("created_at", -1), limit=limit)


def reply_message(message_id, reply_text, replied_by) -> bool:
    """Admin reply. Clears the admin's unread flag, raises the user's."""
    return _update("messages", {"id": int(message_id)},
                   {"reply": reply_text, "replied_by": replied_by,
                    "replied_at": time.time(), "status": "replied",
                    "admin_unread": 0, "user_unread": 1}) > 0


def mark_messages_read(*, for_admin=False, from_username=None) -> int:
    """Clear the unread flag for whichever side just looked at the thread."""
    if for_admin:
        return _update("messages", {"admin_unread": 1}, {"admin_unread": 0})
    if from_username:
        return _update("messages",
                       {"from_username": from_username, "user_unread": 1},
                       {"user_unread": 0})
    return 0


def count_unread_messages(*, for_admin=False, from_username=None) -> int:
    c = _coll("messages")
    if c is None:
        return 0
    try:
        if for_admin:
            return c.count_documents({"admin_unread": 1})
        if from_username:
            return c.count_documents({"from_username": from_username,
                                      "user_unread": 1})
    except Exception:
        logger.exception("Unread message count failed")
    return 0


# --------------------------------------------------------------------------- #
# USER CREDENTIALS & MESSAGES COMPATIBILITY SURFACE                           #
# --------------------------------------------------------------------------- #
def save_user_credentials(username: str, email: str = None, password_hash: str = None) -> bool:
    c = _coll("user_credentials")
    if c is None:
        return False
    try:
        now = time.time()
        doc = c.find_one({"username": username})
        if doc:
            upd = {"updated_at": now}
            if email is not None:
                upd["email"] = email
            if password_hash is not None:
                upd["password_hash"] = password_hash
            c.update_one({"username": username}, {"$set": upd})
        else:
            c.insert_one({
                "username": username,
                "email": email or "",
                "password_hash": password_hash or "",
                "updated_at": now
            })
        return True
    except Exception:
        logger.exception("Could not save user credentials for %s", username)
        return False


def get_user_credentials(username: str = None):
    if username:
        return _find("user_credentials", {"username": username})
    return _find("user_credentials")


def add_user_message(sender_username: str, sender_role: str, message: str, photo: str = None):
    return _insert("user_messages", {
        "sender_username": sender_username,
        "sender_role": sender_role,
        "message": message,
        "photo": photo,
        "admin_reply": None,
        "reply_timestamp": None,
        "status": "pending",
        "timestamp": time.time()
    })


def get_user_messages(username: str = None, limit: int = 50):
    flt = {}
    if username:
        flt["sender_username"] = username
    return _find("user_messages", flt, sort=("timestamp", -1), limit=limit)


def reply_user_message(msg_id: int, admin_reply: str) -> bool:
    return _update("user_messages", {"id": int(msg_id)}, {
        "admin_reply": admin_reply,
        "reply_timestamp": time.time(),
        "status": "replied"
    }) > 0

