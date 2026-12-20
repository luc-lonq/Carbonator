"""Log in with osu!: OAuth, then a session cookie."""
import hashlib
import json
import os
import secrets
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Cookie, Depends, HTTPException
from fastapi.responses import RedirectResponse, Response

from .db import db, now

OSU = "https://osu.ppy.sh"
SESSION, STATE = "session", "oauth_state"
SESSION_LIFE = timedelta(days=30)

router = APIRouter(prefix="/api/auth")
users = APIRouter(prefix="/api/users")


def hashed(token):
    """Sessions are stored hashed: a copy of the base does not log anyone in."""
    return hashlib.sha256(token.encode()).hexdigest()


def redirect_uri():
    return os.environ.get("OSU_REDIRECT_URI", "http://localhost:5173/api/auth/callback")


def set_cookie(response, name, value, max_age):
    response.set_cookie(name, value, max_age=max_age, httponly=True, samesite="lax", secure=redirect_uri().startswith("https://"))


def osu(url, data=None, token=None):
    headers = {"Accept": "application/json", "User-Agent": "Carbonator"} | ({"Authorization": f"Bearer {token}"} if token else {})
    with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=10) as r:
        return json.load(r)


def osu_me(code):
    """The osu! profile of whoever logged in and came back with this code."""
    form = dict(client_id=os.environ["OSU_CLIENT_ID"], client_secret=os.environ["OSU_CLIENT_SECRET"], code=code,
                grant_type="authorization_code", redirect_uri=redirect_uri())
    token = osu(f"{OSU}/oauth/token", urllib.parse.urlencode(form).encode())["access_token"]
    return osu(f"{OSU}/api/v2/me", token=token)


def logged_in(session: str | None = Cookie(None)):
    """The player of the session cookie, None when nobody is logged in."""
    if session:
        with db() as con:
            user = con.execute("SELECT users.* FROM sessions JOIN users ON users.id = sessions.user_id WHERE token = ? AND sessions.created_at > ?",
                               (hashed(session), (datetime.now(timezone.utc) - SESSION_LIFE).isoformat(timespec="seconds"))).fetchone()
        if user:
            return dict(user)
    return None


def current_user(user=Depends(logged_in)):
    if user is None:
        raise HTTPException(401, "log in with osu! first")
    return user


@router.get("/login")
def login():
    if not os.environ.get("OSU_CLIENT_ID"):
        raise HTTPException(503, "osu! login is not set up")
    state = secrets.token_urlsafe(16)
    query = dict(client_id=os.environ["OSU_CLIENT_ID"], redirect_uri=redirect_uri(), response_type="code", scope="identify", state=state)
    response = RedirectResponse(f"{OSU}/oauth/authorize?{urllib.parse.urlencode(query)}")
    set_cookie(response, STATE, state, 600)
    return response


@router.get("/callback")
def callback(code: str | None = None, state: str | None = None, oauth_state: str | None = Cookie(None)):
    response = RedirectResponse("/")
    response.delete_cookie(STATE)
    if code is None:   # the player said no on osu!
        return response
    if not state or not oauth_state or not secrets.compare_digest(state, oauth_state):
        raise HTTPException(400, "the login expired, try again")
    try:
        me = osu_me(code)
    except urllib.error.URLError:
        raise HTTPException(502, "osu! refused the login")
    token = secrets.token_urlsafe(32)
    with db() as con:
        con.execute("INSERT INTO users (id, username, avatar_url) VALUES (?, ?, ?) ON CONFLICT (id) DO UPDATE SET username = excluded.username, "
                    "avatar_url = excluded.avatar_url", (me["id"], me["username"], me["avatar_url"]))
        con.execute("INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)", (hashed(token), me["id"], now()))
    set_cookie(response, SESSION, token, int(SESSION_LIFE.total_seconds()))
    return response


@router.get("/me")
def me(user=Depends(current_user)):
    return user


@router.post("/logout", status_code=204)
def logout(session: str | None = Cookie(None)):
    if session:
        with db() as con:
            con.execute("DELETE FROM sessions WHERE token = ?", (hashed(session),))
    response = Response(status_code=204)
    response.delete_cookie(SESSION)
    return response


@users.get("/{user_id}")
def player(user_id: int):
    """What a profile shows: the name and avatar from osu!, public there too."""
    with db() as con:
        user = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if user is None:
        raise HTTPException(404, "no such player")
    return dict(user)
