"""
Load configuration from a .env file into the process environment.

WHY THIS EXISTS
---------------
Settings are read with os.environ.get(), which only sees variables the process
was actually given. A .env file sitting next to run.py is NOT read by Python
automatically -- so a correctly written .env still had no effect, and SMTP
stayed unconfigured while appearing configured.

FORMAT: one KEY=value per line.

    SMTP_HOST=smtp.gmail.com
    SMTP_PORT=587

NOT shell syntax. `setx SMTP_HOST "smtp.gmail.com"` is a Windows COMMAND you
type in a terminal; written inside a .env file it is just text, and the key
would end up literally named "setx SMTP_HOST". This loader detects that exact
mistake and repairs it rather than silently ignoring the line, because the
symptom -- no email, no error -- is very hard to diagnose.

Real environment variables always win over the file, so a value exported in the
shell is not overridden by a stale .env.
"""
import logging
import os
import re

logger = logging.getLogger("env")

# `setx KEY "value"` / `export KEY=value` / `set KEY=value` written into a .env
_SHELL_PREFIX = re.compile(r'^\s*(setx|set|export)\s+', re.IGNORECASE)


def _parse_line(raw: str):
    """Return (key, value) from one line, or None if there is nothing to set."""
    line = raw.strip()
    if not line or line.startswith("#"):
        return None

    # Repair shell-command syntax instead of ignoring it.
    shell = _SHELL_PREFIX.match(line)
    if shell:
        line = _SHELL_PREFIX.sub("", line, count=1)
        # `setx KEY "value"` separates with a space; `set KEY=value` with '='.
        if "=" not in line:
            parts = line.split(None, 1)
            if len(parts) != 2:
                return None
            key, value = parts
        else:
            key, value = line.split("=", 1)
    else:
        if "=" not in line:
            return None
        key, value = line.split("=", 1)

    key = key.strip()
    value = value.strip()
    # Strip one matching pair of surrounding quotes.
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    if not key or not key.replace("_", "").isalnum():
        return None
    return key, value, bool(shell)


def load_env(path: str) -> int:
    """Load `path` into os.environ. Returns how many variables were set."""
    if not os.path.exists(path):
        return 0

    loaded = 0
    repaired = []
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            for raw in f:
                parsed = _parse_line(raw)
                if not parsed:
                    continue
                key, value, was_shell = parsed
                if was_shell:
                    repaired.append(key)
                # A real environment variable beats the file.
                if key not in os.environ:
                    os.environ[key] = value
                    loaded += 1
    except Exception:
        logger.exception("Could not read %s", path)
        return 0

    if repaired:
        logger.warning(
            ".env contains shell commands (%s). Those lines were interpreted "
            "anyway, but the file should hold plain KEY=value pairs.",
            ", ".join(sorted(set(repaired))))
    if loaded:
        logger.info("Loaded %d setting(s) from %s", loaded, os.path.basename(path))
    return loaded
