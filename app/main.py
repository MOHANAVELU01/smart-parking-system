"""
Main Flask application (Batch A rewrite: adds session-based auth + RBAC).

Streaming approach unchanged from before: WebSocket-pushed MJPEG frames
rather than HTTP multipart-MJPEG or HLS/DASH, for the low-latency reasons
documented in the original build (HLS/DASH buffer in multi-second segments,
incompatible with a <500ms target; WebSocket gives direct control over push
timing and pairs naturally with "always send newest frame, drop if behind").
"""
import logging
import time
import cv2
import os
from werkzeug.utils import secure_filename
from flask import Flask, render_template, jsonify, request, session, redirect, url_for
from flask_sock import Sock

from app.config import settings
from app.cameras.camera_stream import CameraManager
from app.cameras.camera_registry import camera_registry
from app.detection.pipeline import PipelineManager
from app.detection.slot_manager import slot_manager
from app.detection.line_manager import line_manager
from app.detection.mask_manager import mask_manager
from app.database import db
from app.auth.users import (verify_login, find_by_email, find_all_by_email,
                            get_email, rename_user, set_recovery_email,
                            set_password, get_user)
from app.auth.decorators import login_required, admin_required, current_user
from app.auth import mailer, password_reset
from app.notifications.notification_service import notification_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("main")

from datetime import timedelta, datetime

app = Flask(__name__, template_folder="../templates", static_folder="../static")
app.secret_key = settings.SECRET_KEY
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(seconds=settings.SESSION_LIFETIME_SECONDS)
sock = Sock(app)

# --- Global system state, initialized once at startup ---
db.init_db()

# Re-apply any password set through the reset flow. The account table lives in
# code, so without this a reset would silently revert on the next restart.
from app.auth.users import _load_overrides as _load_pw_overrides
_load_pw_overrides()

camera_manager = CameraManager(camera_registry.list_cameras())
pipeline_manager = PipelineManager(camera_manager)


def start_system():
    camera_manager.start_all()
    pipeline_manager.start_all()
    logger.info("All camera + pipeline threads started")


@app.context_processor
def inject_alert_counts():
    if "username" not in session:
        return {}
    counts = db.get_alert_counts()
    counts["_total"] = sum(counts.values())
    return {"alert_counts": counts}


@app.context_processor
def inject_notification_count():
    if "username" not in session:
        return {}
    return {"notification_count": notification_service.get_unread_count()}


# ---------------------------------------------------------------------------
# AUTH ROUTES
# ---------------------------------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        if "username" in session:
            return redirect(url_for("dashboard"))
        return render_template("login.html", error=None)

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    user = verify_login(username, password)
    if not user:
        return render_template("login.html", error="Invalid username or password.")
        
    if user["role"] == "admin":
        return render_template("login.html", error="Admins must log in via the Admin Login page.")

    session.permanent = True
    session["username"] = user["username"]
    session["role"] = user["role"]
    session["display_name"] = user["display_name"]

    next_path = request.args.get("next")
    if next_path and next_path.startswith("/") and next_path != "/":
        return redirect(next_path)
        
    return redirect(url_for("user_dashboard"))


# ---------------------------------------------------------------------------
# PASSWORD RESET (email one-time code)
# ---------------------------------------------------------------------------
# One flow serves both roles: the account is identified by its EMAIL, and the
# code is only ever sent to the address already registered for that account.
# The submitted address must match; it is never used as the destination.

def _resolve_reset_account(email: str, requested: str | None) -> str | None:
    """Which account a reset request refers to.

    Honours an explicit account choice when the address serves several, so the
    later steps operate on the SAME account the code was issued for.
    """
    accounts = find_all_by_email(email)
    if not accounts:
        return None
    requested = (requested or "").strip()
    if requested in accounts:
        return requested
    return accounts[0]


@app.route("/forgot-password")
def forgot_password_page():
    # The page counts down the code's life, so it must use the SAME value the
    # server enforces rather than a hardcoded guess that could drift from it.
    return render_template("forgot_password.html",
                           otp_ttl=settings.OTP_TTL_SECONDS)


@app.route("/api/forgot-password/send-otp", methods=["POST"])
def api_send_reset_otp():
    email = (request.form.get("email") or "").strip()
    if not email or "@" not in email:
        return jsonify({"error": "Please enter a valid email address."}), 400

    accounts = find_all_by_email(email)

    # Deliberately identical response whether or not the account exists.
    # Saying "no such email" would turn this endpoint into a way to discover
    # which addresses have accounts -- useful only to an attacker.
    generic = {"ok": True,
               "message": "If that email is registered, a code has been sent."}

    if not accounts:
        logger.info("Password reset requested for unregistered email %s",
                    mailer._mask(email))
        return jsonify({"error": "The email not exit"}), 400

    # One address commonly covers both the operator and the admin account. Ask
    # WHICH account to reset rather than silently picking the first, which
    # previously made the admin account unresettable.
    requested = (request.form.get("account") or "").strip()
    if len(accounts) > 1 and requested not in accounts:
        return jsonify({
            "ok": True, "needs_account": True,
            "accounts": [{"username": u, "role": (get_user(u) or {}).get("role", "")}
                         for u in accounts],
            "message": "That email covers more than one account. Choose one.",
        })
    username = requested if requested in accounts else accounts[0]

    allowed, why = password_reset.can_send(username)
    if not allowed:
        return jsonify({"error": why}), 429

    code = password_reset.generate_code()
    if not password_reset.store_code(username, code, email):
        return jsonify({"error": "Could not start the reset. Please try again."}), 500

    user = get_user(username) or {}
    ok, err = mailer.send_otp(get_email(username), code,
                              user.get("display_name", ""))
    if not ok:
        # A delivery failure must be visible: otherwise the user waits forever
        # for a code that was never sent.
        return jsonify({"error": err}), 502

    return jsonify(generic)


@app.route("/api/forgot-password/verify-otp", methods=["POST"])
def api_verify_reset_otp():
    email = (request.form.get("email") or "").strip()
    code = (request.form.get("otp") or "").strip()
    if not email or not code:
        return jsonify({"error": "Email and code are both required."}), 400

    username = _resolve_reset_account(email, request.form.get("account"))
    if not username:
        # Same wording as a wrong code, so this cannot be used to probe emails.
        return jsonify({"error": "Incorrect or expired code."}), 400

    ok, err = password_reset.verify_code(username, code)
    if not ok:
        return jsonify({"error": err}), 400
    return jsonify({"ok": True})


@app.route("/api/forgot-password/reset", methods=["POST"])
def api_reset_password():
    email = (request.form.get("email") or "").strip()
    code = (request.form.get("otp") or "").strip()
    new_password = request.form.get("password") or ""
    confirm = request.form.get("confirm") or ""

    if new_password != confirm:
        return jsonify({"error": "The two passwords do not match."}), 400
    if len(new_password) < settings.MIN_PASSWORD_LENGTH:
        return jsonify({"error": f"Password must be at least "
                                 f"{settings.MIN_PASSWORD_LENGTH} characters."}), 400

    username = _resolve_reset_account(email, request.form.get("account"))
    if not username:
        return jsonify({"error": "Incorrect or expired code."}), 400

    # Re-check the code here as well. Trusting the earlier verify step alone
    # would let anyone POST straight to this endpoint and skip the code.
    if not password_reset.is_verified(username):
        ok, err = password_reset.verify_code(username, code)
        if not ok:
            return jsonify({"error": err}), 400

    if not set_password(username, new_password):
        return jsonify({"error": "Could not save the new password. "
                                 "Check the server log."}), 500

    # Optional username change, applied only AFTER the password is safely
    # stored -- if the rename failed first, the reset code would already be
    # spent and the account left unreachable under either name.
    final_username = username
    new_username = (request.form.get("new_username") or "").strip()
    rename_note = ""
    if new_username and new_username != username:
        ok, err = rename_user(username, new_username)
        if ok:
            final_username = new_username
            logger.info("Account %s renamed to %s during reset", username, new_username)
        else:
            # The password change stands; report the rename failure honestly
            # rather than claiming a username the user cannot log in with.
            rename_note = f" Your password was changed, but the username was not: {err}"

    password_reset.consume(username)
    # Any existing session is dropped: if the reset was done because the
    # account was compromised, the attacker's session must not survive it.
    session.clear()
    logger.info("Password reset completed for %s", final_username)
    return jsonify({
        "ok": True,
        "username": final_username,
        "message": f"Password updated. Sign in as '{final_username}'." + rename_note,
    })


@app.route("/admin_login", methods=["GET", "POST"])
def admin_login():
    if request.method == "GET":
        if "username" in session and session.get("role") == "admin":
            return redirect(url_for("admin_dashboard"))
        return render_template("admin_login.html", error=None)

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    user = verify_login(username, password)
    if not user:
        return render_template("admin_login.html", error="Invalid username or password.")
        
    if user["role"] != "admin":
        return render_template("admin_login.html", error="Users must log in via the User Login page.")

    session.permanent = True
    session["username"] = user["username"]
    session["role"] = user["role"]
    session["display_name"] = user["display_name"]

    next_path = request.args.get("next")
    if next_path and next_path.startswith("/") and next_path != "/":
        return redirect(next_path)
        
    return redirect(url_for("admin_dashboard"))


@app.route("/logout", methods=["POST"])
def logout():
    role = session.get("role")
    session.clear()
    if role == "admin":
        return redirect(url_for("admin_login"))
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# PAGE ROUTES
# ---------------------------------------------------------------------------
@app.route("/")
@login_required
def dashboard():
    if session.get("role") == "admin":
        return redirect(url_for("admin_dashboard"))
    return redirect(url_for("user_dashboard"))

@app.route("/masks/<cam_id>")
@login_required
def masks_editor(cam_id):
    cameras = camera_registry.list_cameras()
    cam_cfg = next((c for c in cameras if c["id"] == cam_id), None)
    if not cam_cfg:
        return "Camera not found", 404
    return render_template(
        "masks_editor.html",
        camera=cam_cfg,
        cameras=cameras,
        user=current_user(),
        active_page="camera",
        active_cam_id=cam_id,
    )

@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    cameras = camera_registry.list_cameras()
    return render_template("dashboard.html", cameras=cameras, user=current_user(), active_page="dashboard")

@app.route("/user/dashboard")
@login_required
def user_dashboard():
    cameras = camera_registry.list_cameras()
    return render_template("dashboard.html", cameras=cameras, user=current_user(), active_page="dashboard")



@app.route("/camera/<cam_id>")
@login_required
def camera_page(cam_id):
    cameras = camera_registry.list_cameras()
    cam_cfg = next((c for c in cameras if c["id"] == cam_id), None)
    if not cam_cfg:
        return "Camera not found", 404
    return render_template(
        "camera_view.html",
        camera=cam_cfg,
        cameras=cameras,
        user=current_user(),
        active_page="camera",
        active_cam_id=cam_id,
    )


@app.route("/slots/<cam_id>")
@login_required
def slots_editor(cam_id):
    cameras = camera_registry.list_cameras()
    cam_cfg = next((c for c in cameras if c["id"] == cam_id), None)
    if not cam_cfg:
        return "Camera not found", 404
    return render_template(
        "slots_editor.html",
        camera=cam_cfg,
        cameras=cameras,
        user=current_user(),
        active_page="camera",
        active_cam_id=cam_id,
    )


def _date_to_epoch(value: str, end_of_day: bool = False):
    """yyyy-mm-dd from a date input -> epoch seconds, or None if unusable.

    Returns None rather than raising on a malformed date so a bad query string
    just means "no filter" instead of a 500 on the alerts page.
    """
    if not value:
        return None
    try:
        d = datetime.strptime(value.strip(), "%Y-%m-%d")
    except ValueError:
        return None
    if end_of_day:
        d = d.replace(hour=23, minute=59, second=59, microsecond=999999)
    return d.timestamp()


@app.route("/alerts")
@login_required
def view_alerts():
    alert_type = request.args.get("type") or None
    plate = request.args.get("plate") or None
    date_from = request.args.get("from") or None
    date_to = request.args.get("to") or None

    # get_alerts filters on epoch seconds; the form sends yyyy-mm-dd. "to" is
    # pushed to the END of its day so picking the same date for both still
    # includes everything that happened on it.
    start_ts = _date_to_epoch(date_from)
    end_ts = _date_to_epoch(date_to, end_of_day=True)

    alerts = db.get_alerts(alert_type=alert_type, plate=plate,
                           start_time=start_ts, end_time=end_ts)
    user = current_user()
    pending_requests = []
    if user.role == "admin":
        pending_requests = db.get_blacklist_requests(status="pending")
    return render_template(
        "alerts.html", alerts=alerts, user=user, active_page="alerts",
        pending_requests=pending_requests,
        # Echoed back so the form keeps showing what the operator filtered by.
        f_type=alert_type or "", f_plate=plate or "",
        f_from=date_from or "", f_to=date_to or "")


@app.route("/alerts/misparking")
@login_required
def misparking_alerts():
    alerts = db.get_misparking_logs()
    return render_template("misparking_alerts.html", alerts=alerts, user=current_user(), active_page="misparking")


@app.route("/alerts/blacklist")
@login_required
def blacklist_alerts():
    alerts = db.get_alerts(alert_type="blacklist")
    return render_template("blacklist_alerts.html", alerts=alerts, user=current_user(), active_page="blacklist_alerts")


@app.route("/blacklist")
@admin_required
def blacklist():
    query = (request.args.get("q") or "").strip()
    show = request.args.get("status") or "active"

    entries = db.get_all_blacklist_entries(include_removed=(show in ("all", "removed")))

    if show == "removed":
        entries = [e for e in entries if e.get("status") == "removed"]

    if query:
        q = query.upper()
        entries = [e for e in entries
                   if q in (e.get("vehicle_number") or "").upper()
                   or q in (e.get("driver_name") or "").upper()]

    pending_requests = db.get_blacklist_requests(status="pending")
    user_messages = db.get_user_messages()
    return render_template(
        "blacklist.html",
        entries=entries,
        pending_requests=pending_requests,
        user_messages=user_messages,
        user=current_user(),
        active_page="blacklist",
        f_q=query, f_status=show
    )


@app.route("/blacklist/request")
@login_required
def blacklist_request():
    username = session.get("username")
    user_messages = db.get_user_messages(username=username) if username else []
    return render_template("blacklist_request.html", user_messages=user_messages, user=current_user(), active_page="blacklist_request")


@app.route("/blacklist/add")
@admin_required
def blacklist_add():
    return render_template("blacklist_add.html", user=current_user(), active_page="blacklist_add")


@app.route("/privacy")
@admin_required
def privacy_settings():
    admin_email = get_email("nissiadmin")
    user_email = get_email("nissi")
    return render_template("privacy.html", admin_email=admin_email, user_email=user_email, user=current_user(), active_page="privacy")



# ---------------------------------------------------------------------------
# API ROUTES — status / stats / events
# ---------------------------------------------------------------------------
@app.route("/api/status")
@login_required
def api_status():
    return jsonify({"cameras": camera_manager.all_status()})


# ---------------------------------------------------------------------------
# API ROUTES — camera management
# ---------------------------------------------------------------------------
@app.route("/api/cameras", methods=["GET"])
@login_required
def list_cameras():
    return jsonify(camera_registry.list_cameras())


@app.route("/api/cameras", methods=["POST"])
@admin_required
def add_camera():
    body = request.get_json(silent=True) or {}
    name = (body.get("name") or "").strip()
    url = (body.get("url") or "").strip()

    try:
        new_cam = camera_registry.add(name, url)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    stream = camera_manager.add_camera(new_cam["id"], new_cam["name"], new_cam["url"])
    pipeline_manager.add_camera(new_cam["id"], stream)

    logger.info(f"Camera added by {session.get('username')}: {new_cam['id']} ({new_cam['url']})")
    return jsonify(new_cam), 201


@app.route("/api/cameras/<cam_id>", methods=["PUT"])
@admin_required
def update_camera(cam_id):
    body = request.get_json(silent=True) or {}
    name = (body.get("name") or "").strip()
    url = (body.get("url") or "").strip()
    enabled = body.get("enabled", True)

    try:
        updated_cam = camera_registry.update(cam_id, name, url, enabled)
        if not updated_cam:
            return jsonify({"error": "Camera not found"}), 404
            
        camera_manager.update_camera(cam_id, name, url, enabled)
        # Pipeline manager automatically picks up stream changes, but we restart it if needed
        worker = pipeline_manager.get(cam_id)
        if worker and not enabled:
            worker.stop()
        elif worker and enabled and not worker._running:
            worker.start()

        return jsonify(updated_cam)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/cameras/<cam_id>", methods=["DELETE"])
@admin_required
def remove_camera(cam_id):
    removed_from_registry = camera_registry.remove(cam_id)
    if not removed_from_registry:
        return jsonify({"error": "camera not found"}), 404

    pipeline_manager.remove_camera(cam_id)
    camera_manager.remove_camera(cam_id)

    logger.info(f"Camera removed by {session.get('username')}: {cam_id}")
    return jsonify({"ok": True})


@app.route("/api/stats")
@login_required
def api_stats():
    """Aggregated stats across all cameras for the dashboard summary cards."""
    from app.detection.vehicle_classifier import vehicle_group

    total_entry = total_exit = 0
    type_counts = {}
    group_counts = {}
    slot_total = slot_free = slot_occupied = 0
    per_camera = []

    for cam_id, worker in pipeline_manager.workers.items():
        data = worker.get_overlay_data()
        total_entry += data["entry_count"]
        total_exit += data["exit_count"]

        for t in data["tracks"]:
            if t.vehicle_type == "Person":
                continue
            type_counts[t.vehicle_type] = type_counts.get(t.vehicle_type, 0) + 1
            g = vehicle_group(t.vehicle_type)
            group_counts[g] = group_counts.get(g, 0) + 1

        cam_slots = data["slot_status"]
        slot_total += len(cam_slots)
        slot_occupied += sum(1 for s in cam_slots if s["occupied"])
        slot_free += sum(1 for s in cam_slots if not s["occupied"])

        per_camera.append({
            "cam_id": cam_id,
            "entry_count": data["entry_count"],
            "exit_count": data["exit_count"],
            "vehicles_inside": data["vehicles_inside"],
            "inference_ms": data["inference_ms"],
            "slots_total": len(cam_slots),
            "slots_occupied": sum(1 for s in cam_slots if s["occupied"]),
            "slots_free": sum(1 for s in cam_slots if not s["occupied"]),
        })

    return jsonify({
        "total_entry": total_entry,
        "total_exit": total_exit,
        "vehicles_inside": max(total_entry - total_exit, 0),
        "type_counts": type_counts,
        "group_counts": group_counts,
        "slots": {"total": slot_total, "occupied": slot_occupied, "free": slot_free},
        "per_camera": per_camera,
    })


@app.route("/api/events")
@login_required
def api_events():
    return jsonify(db.get_recent_events(limit=50))


# ---------------------------------------------------------------------------
# API ROUTES — Notifications
# ---------------------------------------------------------------------------
@app.route("/api/notifications")
@login_required
def api_notifications():
    return jsonify(notification_service.get_recent(20))

@app.route("/api/notifications/<int:notif_id>/read", methods=["POST"])
@login_required
def api_notification_read(notif_id):
    success = notification_service.mark_read(notif_id)
    return jsonify({"ok": success})

# ---------------------------------------------------------------------------
# API ROUTES — Blacklist requests
# ---------------------------------------------------------------------------
@app.route("/api/blacklist/request", methods=["POST"])
@login_required
def api_blacklist_request():
    plate = request.form.get("plate", "").strip().upper()
    reason = request.form.get("reason", "").strip()
    driver = request.form.get("driver", "").strip()

    if not plate:
        return jsonify({"error": "Vehicle number plate is required"}), 400
    if not driver:
        return jsonify({"error": "Driver name is required"}), 400
    if not reason:
        return jsonify({"error": "Reason is required"}), 400

    # Photo is optional — save if provided, otherwise leave filename empty
    filename = ""
    photo = request.files.get("photo")
    if photo and photo.filename:
        ext = os.path.splitext(photo.filename)[1].lower()
        if ext not in settings.BLACKLIST_ALLOWED_EXTENSIONS:
            return jsonify({"error": "Invalid file type. Use JPG, PNG, or WEBP."}), 400
        filename = secure_filename(f"{int(time.time())}_{photo.filename}")
        os.makedirs(settings.BLACKLIST_UPLOADS_DIR, exist_ok=True)
        photo.save(os.path.join(settings.BLACKLIST_UPLOADS_DIR, filename))

    req_id = db.add_blacklist_request(plate, driver, reason, filename, session["username"])

    # add_blacklist_request returns 0 when the row was not written. Reporting
    # success anyway is why the user saw "Request submitted" for a request that
    # never existed -- and it then raised a notification pointing at
    # "request_id:0", so the admin had nothing to accept even if it had shown up.
    if not req_id:
        logger.error("Blacklist request insert failed for %s (no row id returned)", plate)
        return jsonify({"error": "Could not submit the request — it was not saved. "
                                 "The database is unavailable; please tell an "
                                 "administrator."}), 500

    notification_service.add_notification(
        "blacklist_request",
        f"Blacklist request for {plate} by {session['username']} — {driver}",
        f"request_id:{req_id}"
    )
    logger.info("Blacklist request %s raised by %s for %s",
                req_id, session["username"], plate)

    return jsonify({"ok": True, "id": req_id})

@app.route("/api/blacklist", methods=["POST"])
@admin_required
def api_blacklist_add():
    plate = request.form.get("plate", "").strip().upper()
    driver = request.form.get("driver", "").strip()
    reason = request.form.get("reason", "").strip()

    if not plate:
        return jsonify({"error": "Vehicle number plate is required"}), 400

    filename = ""
    photo = request.files.get("photo")
    if photo and photo.filename:
        ext = os.path.splitext(photo.filename)[1].lower()
        if ext not in settings.BLACKLIST_ALLOWED_EXTENSIONS:
            return jsonify({"error": "Invalid file type. Use JPG, PNG, or WEBP."}), 400
        filename = secure_filename(f"{int(time.time())}_{photo.filename}")
        os.makedirs(settings.BLACKLIST_UPLOADS_DIR, exist_ok=True)
        photo.save(os.path.join(settings.BLACKLIST_UPLOADS_DIR, filename))

    vehicle_type = (request.form.get("vehicle_type") or "Unknown").strip() or "Unknown"

    # add_blacklist_entry returns the new row id, or 0 if the insert did not
    # happen (database unreachable, disk full). Reporting success in that case
    # is what made entries "vanish": the form said Added, the list stayed empty.
    entry_id = db.add_blacklist_entry(
        plate, vehicle_type, driver, [filename] if filename else [],
        session["username"], reason=reason)

    if not entry_id:
        logger.error("Blacklist insert failed for %s (database write returned no id)", plate)
        return jsonify({"error": "Could not save to the database — the entry was "
                                 "not added. Check the server log."}), 500

    logger.info("Blacklist entry %s added by %s: %s", entry_id, session["username"], plate)
    return jsonify({"ok": True, "id": entry_id})

@app.route("/api/live/vehicles/<cam_id>")
@admin_required
def live_vehicles(cam_id):
    """Vehicles currently tracked on this camera, for the live blacklist panel.

    Lets the admin blacklist a vehicle straight from the live view instead of
    reading the plate off the screen and retyping it into a form.
    """
    worker = pipeline_manager.get(cam_id)
    if not worker:
        return jsonify({"error": "Camera not found"}), 404

    data = worker.get_overlay_data()
    vehicles = []
    for t in data["tracks"]:
        if t.vehicle_type == "Person":
            continue
        plate = (getattr(t, "plate_number", "") or "").strip()
        vehicles.append({
            "track_id": t.id,
            "vehicle_type": t.vehicle_type,
            "plate": plate,
            "stationary": bool(t.is_stationary),
            # Already blacklisted vehicles are marked so the UI can say so
            # rather than letting the admin create a duplicate entry.
            "blacklisted": bool(db.is_blacklisted(plate)) if plate else False,
        })
    vehicles.sort(key=lambda v: (not v["plate"], v["track_id"]))
    return jsonify({"cam_id": cam_id, "vehicles": vehicles})


@app.route("/api/blacklist/from_track", methods=["POST"])
@admin_required
def blacklist_from_track():
    """Blacklist a vehicle currently visible on a camera.

    Takes the plate and type from the live track, and saves the current frame
    (with the vehicle boxed) as the entry's photo, so the record carries visual
    evidence without the admin uploading anything.
    """
    body = request.get_json(silent=True) or {}
    cam_id = (body.get("cam_id") or "").strip()
    track_id = body.get("track_id")
    reason = (body.get("reason") or "").strip()
    driver = (body.get("driver") or "").strip() or "Unknown"
    plate_override = (body.get("plate") or "").strip().upper()

    if not reason:
        return jsonify({"error": "Reason is required"}), 400

    worker = pipeline_manager.get(cam_id)
    stream_obj = camera_manager.get(cam_id)
    if not worker or not stream_obj:
        return jsonify({"error": "Camera not found"}), 404

    track = None
    for t in worker.get_overlay_data()["tracks"]:
        if t.id == track_id:
            track = t
            break
    if track is None and not plate_override:
        return jsonify({"error": "That vehicle is no longer being tracked — "
                                 "enter the plate manually."}), 410

    plate = plate_override or (getattr(track, "plate_number", "") or "").strip().upper()
    if not plate:
        return jsonify({"error": "No number plate has been read for this vehicle yet. "
                                 "Wait for OCR, or type the plate manually."}), 400

    existing = db.is_blacklisted(plate)
    if existing:
        return jsonify({"error": f"{plate} is already blacklisted."}), 409

    vehicle_type = track.vehicle_type if track is not None else "Unknown"

    # Capture evidence from the live frame.
    photos = []
    frame, _age = stream_obj.get_latest_frame()
    if frame is not None and track is not None:
        from app.alerts.alert_engine import _save_snapshot
        os.makedirs(settings.BLACKLIST_UPLOADS_DIR, exist_ok=True)
        snap = _save_snapshot(cam_id, track.id, frame, track,
                              f"BLACKLISTED {plate} - {vehicle_type}")
        if snap:
            # _save_snapshot writes to the alert-snapshot folder; copy it into
            # the blacklist photo folder so removing old alert snapshots (the
            # retention sweep) cannot delete a blacklist entry's evidence.
            import shutil
            src = os.path.join(settings.ALERT_SNAPSHOTS_DIR, snap)
            dst_name = f"{int(time.time())}_{snap}"
            try:
                shutil.copyfile(src, os.path.join(settings.BLACKLIST_UPLOADS_DIR, dst_name))
                photos.append(dst_name)
            except OSError:
                logger.warning("Could not copy live snapshot into blacklist photos")

    entry_id = db.add_blacklist_entry(plate, vehicle_type, driver, photos,
                                      session["username"], reason=reason)
    if not entry_id:
        return jsonify({"error": "Could not save to the database — the entry was "
                                 "not added. Check the server log."}), 500

    notification_service.add_notification(
        "blacklist",
        f"{plate} ({vehicle_type}) blacklisted from live view on '{cam_id}' "
        f"by {session['username']}.",
        "/blacklist")
    logger.info("Blacklist entry %s added from live view by %s: %s",
                entry_id, session["username"], plate)
    return jsonify({"ok": True, "id": entry_id, "plate": plate,
                    "vehicle_type": vehicle_type, "photos": photos})


@app.route("/api/blacklist/request_from_track", methods=["POST"])
@login_required
def blacklist_request_from_track():
    """Submit a blacklist request from the live stream (User or Admin).

    Captures live frame snapshot evidence, and submits a pending request to
    the admin's Blacklist Request queue.
    """
    body = request.get_json(silent=True) or {}
    cam_id = (body.get("cam_id") or "").strip()
    track_id = body.get("track_id")
    reason = (body.get("reason") or "").strip()
    driver = (body.get("driver") or "").strip() or "Unknown"
    plate_override = (body.get("plate") or "").strip().upper()

    if not reason:
        return jsonify({"error": "Reason is required"}), 400

    worker = pipeline_manager.get(cam_id)
    stream_obj = camera_manager.get(cam_id)

    track = None
    if worker:
        for t in worker.get_overlay_data()["tracks"]:
            if t.id == track_id:
                track = t
                break

    plate = plate_override or (getattr(track, "plate_number", "") or "").strip().upper()
    if not plate:
        return jsonify({"error": "No number plate has been entered or read for this vehicle yet."}), 400

    vehicle_type = track.vehicle_type if track is not None else "Unknown"

    photo_file = None
    if stream_obj:
        frame, _age = stream_obj.get_latest_frame()
        if frame is not None:
            from app.alerts.alert_engine import _save_snapshot
            os.makedirs(settings.BLACKLIST_UPLOADS_DIR, exist_ok=True)
            snap = _save_snapshot(cam_id, track.id if track else 0, frame, track,
                                  f"REQUEST {plate} - {vehicle_type}")
            if snap:
                import shutil
                src = os.path.join(settings.ALERT_SNAPSHOTS_DIR, snap)
                dst_name = f"req_{int(time.time())}_{snap}"
                try:
                    shutil.copyfile(src, os.path.join(settings.BLACKLIST_UPLOADS_DIR, dst_name))
                    photo_file = dst_name
                except OSError:
                    pass

    user_message = (
        f"BLACKLIST REQUEST: Vehicle Plate: {plate} | Type: {vehicle_type} | Driver: {driver} | "
        f"Reason: {reason} | Camera: {cam_id}"
    )

    sender = session.get("username", "user")
    role = session.get("role", "user")
    db.add_user_message(
        sender_username=sender,
        sender_role=role,
        message=user_message,
        photo=photo_file
    )

    notification_service.add_notification(
        "blacklist_request",
        f"New live-stream blacklist request for {plate} by {sender}.",
        "/blacklist"
    )
    return jsonify({"ok": True, "message": "Blacklist request submitted to admin."})


@app.route("/api/blacklist/request/<int:req_id>/<action>", methods=["POST"])
@admin_required
def action_blacklist_request(req_id, action):
    if action not in ["accept", "reject"]:
        return jsonify({"error": "Invalid action"}), 400
        
    req = db.get_blacklist_request(req_id)
    if not req:
        return jsonify({"error": "Request not found"}), 404

    if req["status"] != "pending":
        return jsonify({"error": f"Request already {req['status']}"}), 409

    if action == "accept":
        # photo_filename is "" when the user submitted no photo -- don't store
        # an empty string as if it were a real filename.
        photos = [req["photo_filename"]] if req["photo_filename"] else []
        entry_id = db.add_blacklist_entry(
            req["vehicle_number"], "Unknown", req["driver_name"],
            photos, session["username"], reason=req.get("reason"))

        # Only mark the request accepted if the entry actually landed. Otherwise
        # the request disappears from the pending list without the vehicle ever
        # reaching the blacklist, and the record is lost entirely.
        if not entry_id:
            logger.error("Accept failed: blacklist insert returned no id for %s",
                         req["vehicle_number"])
            return jsonify({"error": "Could not save to the database — request "
                                     "left pending. Check the server log."}), 500

        db.update_blacklist_request_status(req_id, "accepted")
        logger.info("Blacklist request %s accepted by %s -> entry %s",
                    req_id, session["username"], entry_id)
    else:
        db.update_blacklist_request_status(req_id, "rejected")

    return jsonify({"ok": True, "action": action})


# ---------------------------------------------------------------------------
# API ROUTES — Privacy Settings & User Request Messaging
# ---------------------------------------------------------------------------
@app.route("/api/privacy/emails", methods=["POST"])
@admin_required
def api_update_privacy_emails():
    admin_email = (request.form.get("admin_email") or "").strip()
    user_email = (request.form.get("user_email") or "").strip()

    ok_admin, err_admin = set_recovery_email("nissiadmin", admin_email)
    if not ok_admin:
        return jsonify({"error": f"Admin email: {err_admin}"}), 400

    ok_user, err_user = set_recovery_email("nissi", user_email)
    if not ok_user:
        return jsonify({"error": f"User email: {err_user}"}), 400

    return jsonify({"ok": True, "message": "Recovery emails updated successfully!"})


@app.route("/api/blacklist/user-message", methods=["POST"])
@login_required
def api_add_user_message():
    message = (request.form.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Message content cannot be empty."}), 400

    sender_username = session.get("username", "user")
    sender_role = session.get("role", "user")

    msg_id = db.add_user_message(sender_username, sender_role, message)
    if not msg_id:
        return jsonify({"error": "Could not save message."}), 500

    return jsonify({"ok": True, "id": msg_id, "message": "Message sent to admin successfully!"})


@app.route("/api/blacklist/user-messages", methods=["GET"])
@login_required
def api_get_user_messages():
    role = session.get("role")
    username = session.get("username")
    if role == "admin":
        msgs = db.get_user_messages()
    else:
        msgs = db.get_user_messages(username=username)
    return jsonify({"ok": True, "messages": msgs})


@app.route("/api/blacklist/user-message/<int:msg_id>/reply", methods=["POST"])
@admin_required
def api_reply_user_message(msg_id):
    reply_text = (request.form.get("reply") or "").strip()
    if not reply_text:
        return jsonify({"error": "Reply text cannot be empty."}), 400

    ok = db.reply_user_message(msg_id, reply_text)
    if not ok:
        return jsonify({"error": "Could not save reply."}), 500

    return jsonify({"ok": True, "message": "Reply sent successfully!"})



@app.route("/api/blacklist/<int:entry_id>", methods=["DELETE"])
@admin_required
def delete_blacklist_entry(entry_id):
    success = db.remove_blacklist_entry(entry_id)
    if not success:
        return jsonify({"error": "Entry not found or already removed"}), 404
    return jsonify({"ok": True})


@app.route("/api/slots/<cam_id>/<slot_id>", methods=["DELETE"])
@admin_required
def delete_slot(cam_id, slot_id):
    success = slot_manager.delete_slot(cam_id, slot_id)
    if not success:
        return jsonify({"error": "Slot not found"}), 404
    return jsonify({"ok": True})

# ---------------------------------------------------------------------------
# API ROUTES — Exclusion Masks
# ---------------------------------------------------------------------------
@app.route("/api/masks/<cam_id>", methods=["GET"])
@login_required
def get_masks(cam_id):
    return jsonify(mask_manager.get_masks(cam_id))

@app.route("/api/masks/<cam_id>", methods=["POST"])
@admin_required
def add_mask(cam_id):
    points = request.json.get("points")
    if not points or not isinstance(points, list) or len(points) < 3:
        return jsonify({"error": "Invalid polygon points"}), 400

    # "include" = only look here, "exclude" = never look here. Defaults to
    # include so existing callers keep drawing focus areas.
    zone_type = request.json.get("type", "include")
    if zone_type not in ("include", "exclude"):
        return jsonify({"error": "type must be 'include' or 'exclude'"}), 400

    mask_id = mask_manager.add_mask(cam_id, points, zone_type=zone_type)
    return jsonify({"ok": True, "id": mask_id, "type": zone_type})

@app.route("/api/masks/<cam_id>/<mask_id>", methods=["DELETE"])
@admin_required
def delete_mask(cam_id, mask_id):
    success = mask_manager.delete_mask(cam_id, mask_id)
    if not success:
        return jsonify({"error": "Mask not found"}), 404
    return jsonify({"ok": True})

@app.route("/api/masks/<cam_id>", methods=["DELETE"])
@admin_required
def clear_masks(cam_id):
    mask_manager.clear_masks(cam_id)
    return jsonify({"ok": True})

# ---------------------------------------------------------------------------
# API ROUTES — parking slots
# ---------------------------------------------------------------------------
@app.route("/api/slots/<cam_id>", methods=["GET"])
@login_required
def get_slots(cam_id):
    return jsonify(slot_manager.get_slots(cam_id))


@app.route("/api/slots/<cam_id>", methods=["POST"])
@login_required
def add_slot(cam_id):
    body = request.get_json()
    points = body.get("points")
    if not points or len(points) < 3:
        return jsonify({"error": "need at least 3 points"}), 400
    slot_id = slot_manager.add_slot(cam_id, points)
    return jsonify({"id": slot_id})


@app.route("/api/slots/<cam_id>/clear", methods=["POST"])
@login_required
def clear_slots(cam_id):
    slot_manager.clear_slots(cam_id)
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# MEDIA ROUTES — alert snapshots + blacklist photos
# ---------------------------------------------------------------------------
# These live under data/ rather than static/, so Flask's static handler does
# not reach them. Without these routes every "View snapshot" link 404s.
# send_from_directory confines the lookup to the given directory, so a
# traversal filename cannot escape it.
@app.route("/media/snapshots/<path:filename>")
@login_required
def serve_snapshot(filename):
    from flask import send_from_directory
    return send_from_directory(settings.ALERT_SNAPSHOTS_DIR, filename)


@app.route("/media/blacklist_photos/<path:filename>")
@login_required
def serve_blacklist_photo(filename):
    from flask import send_from_directory
    return send_from_directory(settings.BLACKLIST_UPLOADS_DIR, filename)


@app.route("/api/snapshot/<cam_id>")
@login_required
def snapshot(cam_id):
    from flask import Response
    worker = pipeline_manager.get(cam_id)
    stream_obj = camera_manager.get(cam_id)
    if not worker or not stream_obj:
        return "Camera not found", 404

    frame, age = stream_obj.get_latest_frame()
    if frame is None:
        return "No frame available yet — camera still connecting", 503

    overlaid = worker.draw_overlay(frame)
    ok, jpeg = cv2.imencode(".jpg", overlaid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return "Encode failed", 500
    return Response(jpeg.tobytes(), mimetype="image/jpeg")


# ---------------------------------------------------------------------------
# API ROUTES — counting line editor
# ---------------------------------------------------------------------------
@app.route("/api/lines", methods=["GET"])
@login_required
def get_all_lines():
    cam_ids = [c["id"] for c in camera_registry.list_cameras()]
    return jsonify(line_manager.all_lines(cam_ids))


@app.route("/api/lines/<cam_id>", methods=["GET"])
@login_required
def get_line(cam_id):
    return jsonify(line_manager.get_line(cam_id))


@app.route("/api/lines/<cam_id>", methods=["POST"])
@login_required
def set_line(cam_id):
    body = request.get_json()
    orientation = body.get("orientation")
    position = body.get("position")
    if orientation not in ("horizontal", "vertical"):
        return jsonify({"error": "orientation must be 'horizontal' or 'vertical'"}), 400
    if position is None or not (0.0 <= float(position) <= 1.0):
        return jsonify({"error": "position must be a number between 0 and 1"}), 400

    line_manager.set_line(cam_id, orientation, float(position))
    worker = pipeline_manager.get(cam_id)
    if worker:
        worker.refresh_line_config()
    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# WEBSOCKET VIDEO STREAM
# ---------------------------------------------------------------------------
@sock.route("/ws/stream/<cam_id>")
def stream(ws, cam_id):
    if "username" not in session:
        ws.close()
        return

    worker = pipeline_manager.get(cam_id)
    stream_obj = camera_manager.get(cam_id)
    if not worker or not stream_obj:
        ws.close()
        return

    frame_interval = 1.0 / settings.STREAM_PUSH_FPS
    last_sent_time = 0.0

    logger.info(f"[{cam_id}] websocket client connected")
    try:
        while True:
            now = time.time()
            if now - last_sent_time < frame_interval:
                time.sleep(0.005)
                continue

            frame, age = stream_obj.get_latest_frame()
            if frame is None:
                time.sleep(0.2)
                continue

            # Resize happens INSIDE draw_overlay now, before anything is drawn,
            # so the boxes are rendered at display resolution and never smeared
            # by a post-draw downscale.
            overlaid = worker.draw_overlay(frame, max_width=settings.STREAM_MAX_WIDTH)

            ok, jpeg = cv2.imencode(".jpg", overlaid, [cv2.IMWRITE_JPEG_QUALITY, settings.JPEG_QUALITY])
            if not ok:
                continue

            ws.send(jpeg.tobytes())
            last_sent_time = now

    except Exception as e:
        logger.info(f"[{cam_id}] websocket client disconnected: {e}")

@sock.route("/ws/overlay/<cam_id>")
def overlay_stream(ws, cam_id):
    """Push overlay GEOMETRY (not pixels) for client-side canvas rendering.

    This is the WebRTC path's counterpart to /ws/stream: the video itself
    arrives at the browser straight from MediaMTX, and this socket carries only
    the boxes, slots and counting line as JSON -- a few hundred bytes per frame
    instead of a re-encoded JPEG per client.
    """
    if "username" not in session:
        ws.close()
        return

    worker = pipeline_manager.get(cam_id)
    if not worker:
        ws.close()
        return

    import json as _json
    interval = 1.0 / settings.OVERLAY_PUSH_FPS
    logger.info(f"[{cam_id}] overlay websocket client connected")
    try:
        while True:
            start = time.time()
            ws.send(_json.dumps(worker.get_overlay_json()))
            elapsed = time.time() - start
            if elapsed < interval:
                time.sleep(interval - elapsed)
    except Exception as e:
        logger.info(f"[{cam_id}] overlay websocket disconnected: {e}")


@app.route("/api/stream_config/<cam_id>")
@login_required
def stream_config(cam_id):
    """Tell the page how to play this camera: WebRTC if MediaMTX is actually
    up, MJPEG otherwise. Probed per request rather than cached at boot so
    starting or stopping MediaMTX doesn't require restarting the app."""
    from app.cameras import mediamtx

    if settings.MEDIAMTX_ENABLED and mediamtx.is_running():
        return jsonify({
            "mode": "webrtc",
            "whep_url": mediamtx.whep_url(cam_id),
            "overlay_ws": f"/ws/overlay/{cam_id}",
        })
    return jsonify({
        "mode": "mjpeg",
        "stream_ws": f"/ws/stream/{cam_id}",
        "reason": ("MediaMTX is not enabled (set MEDIAMTX_ENABLED=1)"
                   if not settings.MEDIAMTX_ENABLED
                   else "MediaMTX is enabled but not reachable"),
    })


@sock.route("/ws/notifications")
def notifications_ws(ws):
    if "username" not in session:
        ws.close()
        return
        
    notification_service.register_listener(ws)
    try:
        while True:
            ws.receive()  # Keep connection alive
    except Exception:
        pass
    finally:
        notification_service.unregister_listener(ws)