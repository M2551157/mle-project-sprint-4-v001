"""Проверка трёх состояний пользователя через HTTP API."""

import argparse
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from fastapi.testclient import TestClient

from recommendations_service import create_app, recommendation_data_dir

K = 5
COLD_USER = 9_000_000_000


def execute_scenarios(send, directory: Path):
    personal_path = directory / "recommendations.parquet"
    similar_path = directory / "similar.parquet"
    popular = pq.read_table(directory / "top_popular.parquet", columns=["item_id"])["item_id"].to_pylist()
    user_batches = pq.ParquetFile(personal_path).iter_batches(batch_size=512, columns=["user_id"])
    sample_users = list(dict.fromkeys(next(user_batches).column(0).to_pylist()))
    assert len(sample_users) >= 2, "Для проверки нужны два пользователя с рекомендациями."
    warm_user, active_user = sample_users[:2]
    personal = pq.read_table(
        personal_path, columns=["user_id", "item_id"],
        filters=[("user_id", "in", [COLD_USER, warm_user, active_user])],
    )
    assert COLD_USER not in personal["user_id"].to_pylist()
    by_user = {warm_user: [], active_user: []}
    for row in personal.to_pylist():
        by_user[row["user_id"]].append(row["item_id"])
    assert all(by_user.values())

    def request(method, endpoint, user_id, **params):
        response = send(method, endpoint, params={"user_id": user_id, **params}, timeout=30)
        response.raise_for_status()
        return response.json()

    def recommendations(user_id):
        return request("POST", "/recommendations", user_id, k=K)["recs"]

    assert request("GET", "/events", COLD_USER)["events"] == []
    assert request("POST", "/recommendations_offline", COLD_USER, k=K)["source"] == "popular"
    cold = recommendations(COLD_USER)
    assert cold == popular[:K] and cold
    print(f"1. Нет персональной выдачи и истории. Пользователь {COLD_USER}.")
    print(f"   Топ популярных {popular[:K]}, ответ {cold}. OK")

    assert request("GET", "/events", warm_user)["events"] == []
    assert request("POST", "/recommendations_online", warm_user, k=K)["recs"] == []
    assert request("POST", "/recommendations_offline", warm_user, k=K)["source"] == "personal"
    warm = recommendations(warm_user)
    assert warm == by_user[warm_user][:K]
    print(f"2. Есть персональная выдача, история пуста. Пользователь {warm_user}.")
    print(f"   Персональный топ {by_user[warm_user][:K]}, ответ {warm}. OK")

    # Берём исходные треки из реального i2i-файла, а ожидаемый ответ
    # строим напрямую по артефактам, независимо от реализации API.
    example_batch = next(pq.ParquetFile(similar_path).iter_batches(batch_size=500, columns=["item_id_1"]))
    source_ids = list(dict.fromkeys(example_batch.column(0).to_pylist()))
    assert len(source_ids) >= 4
    events = source_ids[:4]
    recent = events[-3:][::-1]
    neighbors = pq.read_table(similar_path, filters=[("item_id_1", "in", recent)]).to_pylist()
    ordered = sorted(neighbors, key=lambda row: (-row["score"], row["item_id_2"]))
    online = list(dict.fromkeys(row["item_id_2"] for row in ordered if row["item_id_2"] not in recent))
    offline = [item for item in by_user[active_user] if item not in recent]
    mixed = list(dict.fromkeys(
        item for pair in zip_longest(online, offline) for item in pair if item is not None
    ))[:K]
    assert online and offline and set(mixed) & (set(online) - set(offline))
    assert set(mixed) & (set(offline) - set(online))
    before = recommendations(active_user)
    for item in events:
        assert request("POST", "/events", active_user, item_id=item)["status"] == "ok"
    assert request("GET", "/events", active_user)["events"] == recent
    assert request("POST", "/recommendations_online", active_user, k=K)["recs"] == online[:K]
    assert request("POST", "/recommendations_offline", active_user, k=K)["source"] == "personal"
    after = recommendations(active_user)
    assert after == mixed and before != after
    assert recommendations(warm_user) == warm
    print(f"3. Есть персональная выдача и история. Пользователь {active_user}, последние события {recent}.")
    print(f"   До событий {before}, онлайн {online[:K]}, офлайн после фильтра {offline[:K]}.")
    print(f"   Ожидалось {mixed}, ответ {after}. История другого пользователя не изменила его выдачу. OK")


def write_fixture(directory):
    pq.write_table(pa.table({"item_id": [20, 21, 22, 23, 24]}), directory / "top_popular.parquet")
    pq.write_table(pa.table({
        "user_id": [1] * 5 + [2] * 5, "item_id": [30, 31, 32, 33, 34, 40, 41, 42, 43, 44],
    }), directory / "recommendations.parquet")
    pq.write_table(pa.table({
        "item_id_1": [10, 11, 12, 12, 13, 13],
        "item_id_2": [70, 50, 51, 40, 50, 52],
        "score": [0.99, 0.6, 0.9, 0.8, 0.95, 0.85],
    }), directory / "similar.parquet")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Адрес запущенного сервиса, например http://127.0.0.1:8000")
    parser.add_argument("--data-dir", type=Path, default=recommendation_data_dir())
    parser.add_argument("--fixture", action="store_true", help="Запустить API с небольшими контрольными данными")
    args = parser.parse_args()
    if args.fixture and args.url:
        parser.error("--fixture запускает отдельный тестовый экземпляр без --url")
    if args.fixture:
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            write_fixture(path)
            print("Источник данных — контрольные Parquet-файлы.")
            with TestClient(create_app(path)) as client:
                execute_scenarios(client.request, path)
    elif args.url:
        print(f"Источник данных — артефакты расчёта. HTTP API — {args.url}.")
        with requests.Session() as session:
            def request(method, endpoint, **kwargs):
                return session.request(method, args.url.rstrip("/") + endpoint, **kwargs)

            execute_scenarios(request, args.data_dir)
    else:
        print("Источник данных — артефакты расчёта. API запущен через ASGI TestClient.")
        with TestClient(create_app(args.data_dir)) as client:
            execute_scenarios(client.request, args.data_dir)
    print("Все три сценария пройдены.")


if __name__ == "__main__":
    main()
