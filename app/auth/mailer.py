"""
SMTP email sender, used for password-reset one-time codes.

CREDENTIALS COME FROM THE ENVIRONMENT, NEVER FROM THIS FILE. A committed
password is a leaked password, and an SMTP account that can send as your
organisation is worth stealing. Configure before starting the app:

    setx SMTP_HOST     "smtp.gmail.com"
    setx SMTP_PORT     "587"
    setx SMTP_USER     "you@example.com"
    setx SMTP_PASSWORD "your-app-password"
    setx SMTP_FROM     "Parking System <you@example.com>"

Gmail note: a normal account password will NOT work. Enable 2-Step
Verification, then create an App Password and use that as SMTP_PASSWORD.

With SMTP unconfigured, send_email() reports a clear failure rather than
pretending to have sent -- a reset flow that silently drops its mail leaves
users waiting for a code that will never arrive.
"""
import logging
import smtplib
import ssl
from email.message import EmailMessage

from app.config import settings

logger = logging.getLogger("mailer")


def is_configured() -> bool:
    """True when enough SMTP settings exist to attempt a send."""
    return bool(settings.SMTP_HOST and settings.SMTP_USER and settings.SMTP_PASSWORD)


def send_email(to_address: str, subject: str, body: str) -> tuple[bool, str]:
    """Send one plain-text email. Returns (ok, error_message).

    Never raises: the caller is an HTTP route, and an SMTP timeout should
    surface as a readable message rather than a 500.
    """
    if not is_configured():
        logger.error("SMTP is not configured -- cannot send mail to %s", to_address)
        return False, ("Email is not configured on the server. "
                       "Set SMTP_HOST, SMTP_USER and SMTP_PASSWORD.")

    # Google displays App Passwords as "abcd efgh ijkl mnop". People paste them
    # with the spaces, and some servers reject the login rather than ignoring
    # them, which reads as a wrong password.
    password = settings.SMTP_PASSWORD.replace(" ", "")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = settings.SMTP_FROM or settings.SMTP_USER
    msg["To"] = to_address
    msg.set_content(body)

    try:
        if settings.SMTP_USE_SSL:
            # Implicit TLS, normally port 465.
            ctx = ssl.create_default_context()
            with smtplib.SMTP_SSL(settings.SMTP_HOST, settings.SMTP_PORT,
                                  timeout=settings.SMTP_TIMEOUT, context=ctx) as s:
                s.login(settings.SMTP_USER, password)
                s.send_message(msg)
        else:
            # STARTTLS, normally port 587. The connection begins in the clear,
            # so starttls() must succeed before login -- otherwise the password
            # would cross the network unencrypted.
            with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT,
                              timeout=settings.SMTP_TIMEOUT) as s:
                s.ehlo()
                s.starttls(context=ssl.create_default_context())
                s.ehlo()
                s.login(settings.SMTP_USER, password)
                s.send_message(msg)

        logger.info("Password-reset email sent to %s", _mask(to_address))
        return True, ""

    except smtplib.SMTPAuthenticationError:
        logger.exception("SMTP authentication failed for user %s", settings.SMTP_USER)
        return False, ("Email login was rejected. For Gmail you must use an "
                       "App Password, not your normal account password.")
    except (smtplib.SMTPException, OSError) as e:
        logger.exception("SMTP send failed")
        return False, f"Could not send the email: {e}"


def _mask(addr: str) -> str:
    """Mask an address for logging -- logs are shared more freely than inboxes."""
    if "@" not in addr:
        return "***"
    name, domain = addr.split("@", 1)
    keep = name[:2] if len(name) > 2 else name[:1]
    return f"{keep}***@{domain}"


def send_otp(to_address: str, code: str, display_name: str = "") -> tuple[bool, str]:
    """Send a password-reset code."""
    who = f" {display_name}" if display_name else ""
    minutes = settings.OTP_TTL_SECONDS // 60
    body = (
        f"Hello{who},\n\n"
        f"Your Parking System password reset code is:\n\n"
        f"    {code}\n\n"
        f"It expires in {minutes} minutes and can be used once.\n\n"
        f"If you did not request a password reset, you can ignore this email "
        f"-- your password has not been changed.\n"
    )
    return send_email(to_address, "Your Parking System password reset code", body)
