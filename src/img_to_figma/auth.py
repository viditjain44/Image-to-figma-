"""One shared team password for the cloud version. Off on your own Mac.

Signing in returns a signed token that expires after 30 days: the web editor keeps it in an HttpOnly
cookie, the Figma plugin sends it as a bearer token. Changing APP_PASSWORD signs everyone out.
"""
import hashlib
import hmac
import os
import time

from fastapi import HTTPException, Request

from . import config

COOKIE = "i2f_session"
MAX_AGE = 30 * 24 * 3600
MIN_LENGTH = 12


def _password() -> str:
    """Fails closed: without a proper password the cloud version serves nobody."""
    password = os.environ.get("APP_PASSWORD", "")
    if len(password) < MIN_LENGTH:
        raise HTTPException(503, f"Set APP_PASSWORD ({MIN_LENGTH}+ characters) in the Vercel project settings.")
    return password


def _sign(expires: str, password: str) -> str:
    key = hashlib.sha256(b"img-to-figma session:" + password.encode()).digest()
    return hmac.new(key, expires.encode(), hashlib.sha256).hexdigest()


def sign_in(attempt: str) -> str:
    password = _password()
    if not hmac.compare_digest(attempt.encode(), password.encode()):
        time.sleep(1)  # slows guessing down
        raise HTTPException(401, "Wrong password")
    expires = str(int(time.time()) + MAX_AGE)
    return f"{expires}.{_sign(expires, password)}"


def require(request: Request) -> None:
    if not config.CLOUD:
        return
    password = _password()
    header = request.headers.get("authorization", "")
    token = header[7:] if header[:7].lower() == "bearer " else request.cookies.get(COOKIE, "")
    expires, _, signature = token.partition(".")
    good = hmac.compare_digest(signature.encode(), _sign(expires, password).encode())
    if not good or not expires.isdigit() or int(expires) < time.time():
        raise HTTPException(401, "Sign in first")
