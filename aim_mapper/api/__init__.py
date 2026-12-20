"""Web API

uvicorn aim_mapper.api:app --reload
"""
from fastapi import FastAPI

from . import auth, likes, maps, preview

app = FastAPI(title="aim-mapper")
app.include_router(auth.router)
app.include_router(auth.users)
app.include_router(maps.router)
app.include_router(likes.router)
app.include_router(preview.router)
