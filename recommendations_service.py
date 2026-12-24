"""HTTP API для выдачи музыкальных рекомендаций."""

import logging
import os
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from itertools import zip_longest
from pathlib import Path
from typing import Annotated

import numpy as np
import pyarrow.parquet as pq
from fastapi import FastAPI, Query, Request

LOGGER = logging.getLogger("uvicorn.error")
HISTORY_LENGTH = 3
MAX_RESULTS = 100
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "recsys" / "recommendations"
UserId = Annotated[int, Query(ge=0)]
Limit = Annotated[int, Query(ge=1, le=MAX_RESULTS)]


def recommendation_data_dir() -> Path:
    return Path(os.environ.get("RECSYS_SERVICE_DIR", DEFAULT_DATA_DIR))


class GroupedTracks:
    """Поиск по сгруппированным строкам Parquet с сохранением порядка выдачи."""

    def __init__(self, path: Path, key: str, item: str, with_scores: bool = False):
        columns = [key, item, "score"] if with_scores else [key, item]
        table = pq.read_table(path, columns=columns)
        keys = table[key].to_numpy()
        if np.any(keys[1:] < keys[:-1]):
            raise ValueError(f"{path.name}: столбец {key} должен быть упорядочен")
        self.starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]]) if keys.size else np.empty(0, dtype=np.intp)
        self.keys = keys[self.starts]
        self.items = table[item].to_numpy()
        self.scores = table["score"].to_numpy() if with_scores else None

    def lookup(self, key: int) -> slice:
        index = int(np.searchsorted(self.keys, key))
        if index == self.keys.size or int(self.keys[index]) != key:
            return slice(0, 0)
        end = self.starts[index + 1] if index + 1 < self.starts.size else self.items.size
        return slice(self.starts[index], end)


class Recommendations:
    def __init__(self, directory: Path):
        self.popular = pq.read_table(directory / "top_popular.parquet", columns=["item_id"])["item_id"].to_pylist()
        self.personal = GroupedTracks(directory / "recommendations.parquet", "user_id", "item_id")
        self.similar = GroupedTracks(directory / "similar.parquet", "item_id_1", "item_id_2", with_scores=True)
        self.history: dict[int, deque[int]] = defaultdict(lambda: deque(maxlen=HISTORY_LENGTH))

    def offline(self, user_id: int) -> tuple[list[int], str]:
        personal = self.personal.items[self.personal.lookup(user_id)]
        if personal.size:
            return personal.tolist(), "personal"
        return self.popular, "popular"

    def online(self, recent: list[int]) -> list[int]:
        seen = set(recent)
        scores: dict[int, float] = {}
        for item_id in recent:
            positions = self.similar.lookup(item_id)
            for candidate, score in zip(
                self.similar.items[positions].tolist(), self.similar.scores[positions].tolist()
            ):
                if candidate not in seen and (candidate not in scores or score > scores[candidate]):
                    scores[candidate] = score
        return sorted(scores, key=lambda item_id: (-scores[item_id], item_id))


def create_app(directory: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = directory if directory is not None else recommendation_data_dir()
        app.state.store = Recommendations(path)
        LOGGER.info("Загружены рекомендации из %s", path)
        yield

    app = FastAPI(title="Рекомендации музыкальных треков", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/events")
    async def add_event(request: Request, user_id: UserId, item_id: UserId):
        request.app.state.store.history[user_id].appendleft(item_id)
        return {"status": "ok"}

    @app.get("/events")
    async def get_events(request: Request, user_id: UserId):
        return {"events": list(request.app.state.store.history.get(user_id, ()))}

    @app.post("/recommendations_offline")
    async def recommendations_offline(request: Request, user_id: UserId, k: Limit = MAX_RESULTS):
        tracks, source = request.app.state.store.offline(user_id)
        return {"recs": tracks[:k], "source": source}

    @app.post("/recommendations_online")
    async def recommendations_online(request: Request, user_id: UserId, k: Limit = MAX_RESULTS):
        store = request.app.state.store
        return {"recs": store.online(list(store.history.get(user_id, ())))[:k]}

    @app.post("/recommendations")
    async def recommendations(request: Request, user_id: UserId, k: Limit = MAX_RESULTS):
        store = request.app.state.store
        recent = list(store.history.get(user_id, ()))
        online = store.online(recent)
        offline, _ = store.offline(user_id)
        seen = set(recent)
        offline = (item for item in offline if item not in seen)
        interleaved = (
            item for pair in zip_longest(online, offline) for item in pair if item is not None
        )
        return {"recs": list(dict.fromkeys(interleaved))[:k]}

    return app


app = create_app()
