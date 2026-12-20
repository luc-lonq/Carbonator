"""A player likes a map, or no longer does."""
from fastapi import APIRouter, Depends

from .auth import current_user
from .db import db, now
from .maps import find_map

router = APIRouter(prefix="/api/maps")


def state(con, map_id, user):
    """The map's likes, and whether the player likes it."""
    return {"likes": con.execute("SELECT COUNT(*) FROM likes WHERE map_id = ?", (map_id,)).fetchone()[0],
            "liked": con.execute("SELECT 1 FROM likes WHERE map_id = ? AND user_id = ?", (map_id, user["id"])).fetchone() is not None}


@router.put("/{map_id}/like")
def like(map_id: int, user=Depends(current_user)):
    find_map(map_id)
    with db() as con:
        con.execute("INSERT OR IGNORE INTO likes VALUES (?, ?, ?)", (user["id"], map_id, now()))
        return state(con, map_id, user)


@router.delete("/{map_id}/like")
def unlike(map_id: int, user=Depends(current_user)):
    find_map(map_id)
    with db() as con:
        con.execute("DELETE FROM likes WHERE map_id = ? AND user_id = ?", (map_id, user["id"]))
        return state(con, map_id, user)
