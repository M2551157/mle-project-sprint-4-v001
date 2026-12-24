"""Подготовка исходных таблиц и расчёт статистики по каталогу."""

from pathlib import Path

import duckdb
import pyarrow.parquet as pq

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "recsys" / "data"
RECOMMENDATIONS_DIR = PROJECT_DIR / "recsys" / "recommendations"
TRAIN_END = "2022-12-16"
LABEL_START = "2022-12-02"


def sql_path(path: Path) -> str:
    return "'" + path.resolve().as_posix().replace("'", "''") + "'"


def connect() -> duckdb.DuckDBPyConnection:
    db = duckdb.connect(config={"threads": 8, "memory_limit": "4GB"})
    db.execute("SET progress_bar_time = 600000")
    return db


def prepare_data(source: Path = PROJECT_DIR, output: Path = DATA_DIR):
    output.mkdir(parents=True, exist_ok=True)
    with connect() as db:
        for alias, file in [
            ("tracks", "tracks.parquet"),
            ("catalog", "catalog_names.parquet"),
            ("interactions", "interactions.parquet"),
        ]:
            path = source / file
            schema = pq.read_schema(path)
            print(file, {field.name: str(field.type) for field in schema if not field.name.startswith("__")})
            db.execute(f"CREATE VIEW {alias} AS FROM read_parquet({sql_path(path)})")

        duplicates = db.execute(
            "SELECT count(*) - count(DISTINCT track_id) FROM tracks"
        ).fetchone()[0]
        if duplicates:
            raise ValueError(f"В каталоге {duplicates:,} повторных или пустых track_id")
        db.execute("""
            CREATE TEMP TABLE names AS
            SELECT type, id::BIGINT AS id, min(trim(name)) AS name
            FROM catalog WHERE id IS NOT NULL AND nullif(trim(name), '') IS NOT NULL
            GROUP BY type, id
        """)
        for column, kind in [("artists", "artist"), ("albums", "album"), ("genres", "genre")]:
            db.execute(f"""
                CREATE TEMP TABLE {column}_audit AS
                SELECT t.track_id,
                       list(DISTINCT n.id ORDER BY n.id) FILTER (WHERE n.id IS NOT NULL) AS valid_ids,
                       count(*) FILTER (WHERE n.id IS NULL) AS invalid
                FROM (SELECT track_id, unnest({column}) AS id FROM tracks) t
                LEFT JOIN names n ON n.type = '{kind}' AND n.id = t.id
                GROUP BY t.track_id
            """)
            missing = db.execute(f"""
                SELECT count(*) FROM tracks WHERE coalesce(len({column}), 0) = 0
            """).fetchone()[0]
            unmatched, references = db.execute(f"""
                SELECT count(*) FILTER (WHERE invalid > 0), coalesce(sum(invalid), 0)
                FROM {column}_audit
            """).fetchone()
            print(f"{column}: без исходных ID {missing:,}, с неизвестными ID {unmatched:,}, "
                  f"удалено ссылок {references:,}.")

        db.execute(f"""
            COPY (
                SELECT t.track_id::BIGINT AS item_id, title.name AS title,
                       coalesce(a.valid_ids, []) AS albums,
                       coalesce(r.valid_ids, []) AS artists,
                       coalesce(g.valid_ids, []) AS genres
                FROM tracks t LEFT JOIN names title ON title.type = 'track' AND title.id = t.track_id
                LEFT JOIN albums_audit a ON a.track_id = t.track_id
                LEFT JOIN artists_audit r ON r.track_id = t.track_id
                LEFT JOIN genres_audit g ON g.track_id = t.track_id
                ORDER BY item_id
            ) TO {sql_path(output / 'items.parquet')} (FORMAT parquet, COMPRESSION zstd)
        """)
        db.execute(f"""
            COPY (
                SELECT e.user_id::BIGINT AS user_id, e.track_id::BIGINT AS item_id,
                       e.track_seq, e.started_at
                FROM interactions e SEMI JOIN tracks t ON e.track_id = t.track_id
                WHERE e.user_id >= 0 AND e.started_at IS NOT NULL
            ) TO {sql_path(output / 'events.parquet')} (FORMAT parquet, COMPRESSION zstd)
        """)
        original_count = pq.ParquetFile(source / "interactions.parquet").metadata.num_rows
        clean_count = pq.ParquetFile(output / "events.parquet").metadata.num_rows
        print(f"Прослушивания: {clean_count:,} из {original_count:,}. Удалено: {original_count - clean_count:,}.")
        genre_names = db.sql("SELECT id, name FROM names WHERE type = 'genre'").df()
    return genre_names


def explore_data(directory: Path, genre_names):
    with connect() as db:
        db.execute(f"CREATE VIEW events AS FROM read_parquet({sql_path(directory / 'events.parquet')})")
        db.execute(f"CREATE VIEW items AS FROM read_parquet({sql_path(directory / 'items.parquet')})")
        db.register("genre_names", genre_names)
        db.execute("CREATE TEMP TABLE item_plays AS SELECT item_id, count(*) AS plays FROM events GROUP BY item_id")
        db.execute("CREATE TEMP TABLE user_plays AS SELECT count(*) AS plays FROM events GROUP BY user_id")
        period = db.execute("SELECT min(started_at), max(started_at) FROM events").fetchone()
        distribution = db.sql("""
            SELECT count(*) AS users, min(plays) AS minimum,
                   quantile_cont(plays, [0.25, 0.5, 0.75, 0.9, 0.99]) AS quantiles,
                   avg(plays) AS mean, max(plays) AS maximum FROM user_plays
        """).df()
        histogram = db.sql("""
            SELECT (floor(log2(plays)))::INTEGER AS power, count(*) AS users
            FROM user_plays GROUP BY power ORDER BY power
        """).df()
        top_tracks = db.sql("""
            SELECT i.item_id, i.title, p.plays FROM item_plays p JOIN items i USING (item_id)
            ORDER BY plays DESC, item_id LIMIT 10
        """).df()
        top_genres = db.sql("""
            WITH totals AS (
                SELECT genre_id, sum(plays / len(genres)) AS weighted_plays
                FROM item_plays JOIN items USING (item_id), unnest(genres) AS g(genre_id)
                GROUP BY genre_id
            )
            SELECT genre_id, name, round(weighted_plays, 1) AS weighted_plays
            FROM totals LEFT JOIN genre_names ON genre_id = id
            ORDER BY weighted_plays DESC, genre_id LIMIT 10
        """).df()
        unheard_count, catalog_size = db.execute("""
            SELECT count(*) FILTER (WHERE plays IS NULL), count(*)
            FROM items LEFT JOIN item_plays USING (item_id)
        """).fetchone()
        unheard_examples = db.sql("""
            SELECT item_id, title FROM items ANTI JOIN item_plays USING (item_id) ORDER BY item_id LIMIT 10
        """).df()
    return period, distribution, histogram, top_tracks, top_genres, unheard_count, catalog_size, unheard_examples
