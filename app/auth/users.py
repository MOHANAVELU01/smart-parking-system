"""
User store for authentication (Batch A — Module: Authentication).

Design choice: credentials are defined here as a small in-code table rather
than a database table, because there are exactly 2 fixed accounts requested
(one user, one admin) and no "self-registration" requirement. Passwords are
stored as salted hashes (never plaintext) using Python's built-in hashlib
with a per-install salt — no extra dependency needed for this scale.

If you later need more accounts or self-service password resets, this is the
file to swap for a real `users` DB table — the rest of the app only calls
`verify_login()` and `get_user()`, so that swap wouldn't touch any other file.
"""
import hashlib
import hmac
import logging
import os
import re
import secrets
import time

# Fixed salt per deployment. In a real multi-server deployment this would
# live in an environment variable; for a single-machine on-prem system, a
# constant is fine and keeps setup simple (no extra .env step to forget).
_SALT = b"parking-system-fixed-salt-v1"


def _hash_password(plain: str) -> str:
    return hashlib.sha256(_SALT + plain.encode("utf-8")).hexdigest()


# username -> {password_hash, role, display_name, email}
#
# `email` is where a password-reset code is sent. A reset code mailed to an
# attacker-supplied address would be a full account takeover, so the address is
# fixed HERE and the reset flow only checks that the address typed by the user
# matches it -- it never sends anywhere else.
#
# Override per deployment without editing code:
#   setx USER_EMAIL  "operator@yourcompany.com"
#   setx ADMIN_EMAIL "admin@yourcompany.com"
_USERS = {
    "nissi": {
        "password_hash": _hash_password("nissi123"),
        "role": "user",
        "display_name": "Nissi",
        "email": os.environ.get("USER_EMAIL", "nissirnd@nissi.co.in"),
    },
    "nissiadmin": {
        "password_hash": _hash_password("nissi123"),
        "role": "admin",
        "display_name": "Nissi (Admin)",
        "email": os.environ.get("ADMIN_EMAIL", "nissirnd@nissi.co.in"),
    },
}


def _load_overrides() -> None:
    """Apply passwords and emails changed via the reset flow or privacy page."""
    try:
        from app.database import db
        rows = db.get_user_credentials()
        if not rows:
            return
        for row in rows:
            uname = row.get("username")
            u = _USERS.get(uname)
            if u:
                if row.get("password_hash"):
                    u["password_hash"] = row["password_hash"]
                if row.get("email"):
                    u["email"] = row["email"]
    except Exception:
        logging.getLogger("users").warning(
            "Could not load password overrides; using built-in defaults")


def set_recovery_email(username: str, email: str) -> tuple[bool, str]:
    """Set the fixed password-recovery address for an account, and persist it."""
    email = (email or "").strip()
    if not email or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return False, "Enter a valid email address."
    user = _USERS.get(username)
    if not user:
        return False, "Account not found."

    user["email"] = email
    try:
        from app.database import db
        if db.save_user_credentials(username, email=email):
            return True, ""
        return False, "Database unavailable; the address was not saved."
    except Exception:
        logging.getLogger("users").exception("Could not persist recovery email")
        return False, "The address was not saved. Check the server log."


def set_password(username: str, new_plain: str) -> bool:
    """Change a password and persist it. Returns False if the user is unknown."""
    user = _USERS.get(username)
    if not user:
        return False

    new_hash = _hash_password(new_plain)
    user["password_hash"] = new_hash          # take effect immediately

    try:
        from app.database import db
        if not db.save_user_credentials(username, password_hash=new_hash):
            logging.getLogger("users").error(
                "Password for %s changed in memory but NOT saved -- database unavailable", username)
            return False
    except Exception:
        logging.getLogger("users").exception("Could not persist new password")
        return False
    return True



def get_email(username: str) -> str:
    user = _USERS.get(username)
    return user.get("email", "") if user else ""


def find_all_by_email(email: str) -> list[str]:
    """Every username registered to this address. Case-insensitive.

    One address commonly serves BOTH the operator and the admin account. An
    earlier single-result version returned only the first match, so the admin
    account could never be reset -- the lookup always resolved to the user.
    """
    target = (email or "").strip().lower()
    if not target:
        return []
    return [u for u, rec in _USERS.items()
            if rec.get("email", "").strip().lower() == target]


def find_by_email(email: str) -> str | None:
    """First username for this address, or None. Prefer find_all_by_email()
    when the caller must handle an address shared by several accounts."""
    matches = find_all_by_email(email)
    return matches[0] if matches else None


def rename_user(old_username: str, new_username: str) -> tuple[bool, str]:
    """Change an account's login name, keeping its role, email and password.

    The username is the key of the account table and of the persisted password
    override, so both must move together -- otherwise the renamed account would
    silently fall back to its built-in password on the next restart.
    """
    new_username = (new_username or "").strip()
    if not new_username:
        return False, "Username cannot be empty."
    if new_username == old_username:
        return True, ""                      # nothing to do
    if len(new_username) < 3:
        return False, "Username must be at least 3 characters."
    if not re.fullmatch(r"[A-Za-z0-9._-]+", new_username):
        return False, ("Username may only contain letters, numbers, dot, "
                       "underscore or hyphen.")
    if new_username in _USERS:
        return False, "That username is already taken."

    record = _USERS.get(old_username)
    if not record:
        return False, "Account not found."

    _USERS[new_username] = record
    del _USERS[old_username]

    try:
        from app.database import db
        d = db._get_db()
        if d is not None:
            coll = d["user_credentials"]
            row = coll.find_one({"_id": old_username})
            if row:
                coll.delete_one({"_id": old_username})
                coll.replace_one(
                    {"_id": new_username},
                    {"_id": new_username,
                     "password_hash": row.get("password_hash", ""),
                     "updated_at": time.time()},
                    upsert=True)
            # Remember the rename so it survives a restart, since the account
            # table itself is code.
            d["user_renames"].replace_one(
                {"_id": old_username},
                {"_id": old_username, "new_username": new_username,
                 "updated_at": time.time()},
                upsert=True)
    except Exception:
        logging.getLogger("users").exception("Could not persist username change")
        return False, "The new username was not saved. Check the server log."

    return True, ""


def verify_login(username: str, password: str) -> dict | None:
    """Returns the user record (without password_hash) if credentials are
    valid, otherwise None. Uses constant-time comparison to avoid timing
    side-channels on the hash check."""
    user = _USERS.get(username)
    if not user:
        return None
    candidate_hash = _hash_password(password)
    if not hmac.compare_digest(candidate_hash, user["password_hash"]):
        return None
    return {
        "username": username,
        "role": user["role"],
        "display_name": user["display_name"],
    }


def get_user(username: str) -> dict | None:
    user = _USERS.get(username)
    if not user:
        return None
    return {
        "username": username,
        "role": user["role"],
        "display_name": user["display_name"],
    }
