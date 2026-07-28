"""
Session-based authentication decorators.

Uses Flask's built-in signed session cookie (server-side secret, client just
holds an opaque signed token) — no extra session-store dependency needed at
this scale (single Flask process, on-prem deployment). If this later needs
to run as multiple Flask worker processes behind a load balancer, swap to
Flask-Session with a shared backend (e.g. filesystem or Redis); nothing in
the route code below would need to change since it only touches `session`.
"""
from functools import wraps
from flask import session, redirect, url_for, request, jsonify


def current_user() -> dict | None:
    if "username" not in session:
        return None
    return {
        "username": session["username"],
        "role": session.get("role"),
        "display_name": session.get("display_name"),
    }


def login_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "username" not in session:
            # API routes (under /api/) get a JSON 401 instead of an HTML
            # redirect, since a redirect response is useless to fetch().
            if request.path.startswith("/api/") or request.path.startswith("/ws/"):
                return jsonify({"error": "authentication required"}), 401
            return redirect(url_for("login", next=request.path))
        return view_func(*args, **kwargs)
    return wrapped


def admin_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "username" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "authentication required"}), 401
            return redirect(url_for("admin_login", next=request.path))
        if session.get("role") != "admin":
            if request.path.startswith("/api/"):
                return jsonify({"error": "admin access required"}), 403
            return "Admin access required.", 403
        return view_func(*args, **kwargs)
    return wrapped
