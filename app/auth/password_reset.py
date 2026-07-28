"""
Password-reset one-time codes.

A reset flow is a way into every account in the system, so this module is
deliberately strict:

  * The code is stored HASHED. A dump of the database must not hand out live
    reset codes for every pending request.
  * Codes EXPIRE (OTP_TTL_SECONDS) and are single-use -- consumed on success.
  * Guesses are CAPPED (OTP_MAX_ATTEMPTS). A 6-digit code is only 10^6
    possibilities, which is trivial to brute force without a limit.
  * Sending is RATE LIMITED, so the endpoint cannot be used to flood someone's
    inbox or burn the SMTP quota.
  * The submitted email must MATCH the address registered for that account.
    Otherwise anyone could redirect an admin reset code to their own inbox.
  * Callers must not reveal whether an account exists -- see the route.

Codes live in MongoDB rather than memory so a reset survives a restart, and so
a second worker process sees the same code it issued.
"""
import hashlib
import hmac
import logging
import secrets
import time

from app.config import settings
from app.database import db

logger = logging.getLogger("password_reset")

_COLLECTION = "password_resets"


def _hash_code(code: str) -> str:
    return hashlib.sha256(f"otp:{code}".encode("utf-8")).hexdigest()


def _coll():
    try:
        d = db._get_db()          # both backends expose the same accessor
        return d[_COLLECTION] if d is not None else None
    except Exception:
        return None


def generate_code() -> str:
    """A cryptographically random 6-digit code.

    secrets, not random: the random module is seeded predictably and is not
    safe for anything that guards an account.
    """
    return f"{secrets.randbelow(10 ** 6):06d}"


def can_send(username: str) -> tuple[bool, str]:
    """Rate-limit reset requests per account."""
    c = _coll()
    if c is None:
        return True, ""          # DB down: the send itself will fail loudly
    try:
        doc = c.find_one({"_id": username})
        if doc and time.time() - doc.get("created_at", 0) < settings.OTP_RESEND_COOLDOWN:
            wait = int(settings.OTP_RESEND_COOLDOWN - (time.time() - doc["created_at"]))
            return False, f"Please wait {wait}s before requesting another code."
    except Exception:
        logger.exception("Rate-limit check failed")
    return True, ""


def store_code(username: str, code: str, email: str) -> bool:
    """Persist a freshly issued code, replacing any previous one."""
    c = _coll()
    if c is None:
        return False
    try:
        c.replace_one(
            {"_id": username},
            {"_id": username,
             "code_hash": _hash_code(code),
             "email": email,
             "created_at": time.time(),
             "expires_at": time.time() + settings.OTP_TTL_SECONDS,
             "attempts": 0,
             "verified": False},
            upsert=True)
        return True
    except Exception:
        logger.exception("Could not store reset code for %s", username)
        return False


def verify_code(username: str, code: str) -> tuple[bool, str]:
    """Check a submitted code. Returns (ok, error_message)."""
    c = _coll()
    if c is None:
        return False, "The server could not verify the code. Try again later."

    try:
        doc = c.find_one({"_id": username})
    except Exception:
        logger.exception("Reset lookup failed")
        return False, "The server could not verify the code. Try again later."

    if not doc:
        return False, "No reset request found. Please request a new code."

    if time.time() > doc.get("expires_at", 0):
        c.delete_one({"_id": username})
        return False, "That code has expired. Please request a new one."

    if doc.get("attempts", 0) >= settings.OTP_MAX_ATTEMPTS:
        c.delete_one({"_id": username})
        return False, "Too many incorrect attempts. Please request a new code."

    # compare_digest, not ==, so a wrong code cannot be narrowed down by timing.
    if not hmac.compare_digest(_hash_code(code), doc.get("code_hash", "")):
        c.update_one({"_id": username}, {"$inc": {"attempts": 1}})
        left = settings.OTP_MAX_ATTEMPTS - doc.get("attempts", 0) - 1
        if left <= 0:
            c.delete_one({"_id": username})
            return False, "Too many incorrect attempts. Please request a new code."
        return False, f"Incorrect code. {left} attempt{'s' if left != 1 else ''} remaining."

    # Correct: mark verified so the reset step can proceed, but do NOT delete
    # yet -- the new password has not been set.
    c.update_one({"_id": username}, {"$set": {"verified": True}})
    return True, ""


def is_verified(username: str) -> bool:
    """True if this account passed OTP verification and has not expired."""
    c = _coll()
    if c is None:
        return False
    try:
        doc = c.find_one({"_id": username})
        return bool(doc and doc.get("verified")
                    and time.time() <= doc.get("expires_at", 0))
    except Exception:
        return False


def consume(username: str) -> None:
    """Invalidate the code once the password has actually been changed."""
    c = _coll()
    if c is None:
        return
    try:
        c.delete_one({"_id": username})
    except Exception:
        logger.exception("Could not clear reset code for %s", username)
