"""Web API

uvicorn aim_mapper.api:app --reload
"""
from fastapi import FastAPI

from . import auth, maps

app = FastAPI(title="aim-mapper")
app.include_router(auth.router)
app.include_router(maps.router)
