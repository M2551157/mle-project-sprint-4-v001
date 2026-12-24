"""ALS, похожие треки, ранжирование CatBoost и оценка на будущем периоде."""

import gc
import os
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostClassifier
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from data_preparation import LABEL_START, TRAIN_END, connect, sql_path

THREADS = min(12, os.cpu_count() or 1)
BATCH = 2048
TOP_K = 100
SIMILAR_K = 20
EVALUATION_K = 10
FEATURES = ["als_score", "log_track_listeners", "log_user_tracks", "repeat_affinity"]


def temporal_split(directory: Path):
    events = sql_path(directory / "events.parquet")
    with connect() as db:
        split = db.sql(f"""
            SELECT CASE WHEN started_at < TIMESTAMP '{TRAIN_END}' THEN 'train' ELSE 'test' END AS part,
                   count(*) AS events, min(started_at) AS first_event, max(started_at) AS last_event
            FROM read_parquet({events}) GROUP BY part ORDER BY first_event
        """).df()
    assert set(split.part) == {"train", "test"}
    assert split.loc[split.part == "train", "last_event"].iloc[0] < pd.Timestamp(TRAIN_END)
    assert split.loc[split.part == "test", "first_event"].iloc[0] >= pd.Timestamp(TRAIN_END)
    return split


def interactions_to_csr(db, events, predicate, users, items, path, *, counts):
    value = ", count(*)::FLOAT AS plays" if counts else ""
    if not path.exists():
        temporary = path.with_suffix(".partial")
        db.execute(f"""
            COPY (SELECT user_id, item_id {value} FROM read_parquet({events})
                  WHERE {predicate} GROUP BY user_id, item_id ORDER BY user_id, item_id)
            TO {sql_path(temporary)} (FORMAT parquet, COMPRESSION zstd)
        """)
        temporary.replace(path)
    parquet = pq.ParquetFile(path)
    size = parquet.metadata.num_rows
    data = np.ones(size, dtype=np.float32 if counts else np.bool_)
    indices = np.empty(size, dtype=np.int32)
    row_sizes = np.zeros(len(users), dtype=np.int64)
    offset = 0
    for batch in parquet.iter_batches(batch_size=524288):
        rows = np.searchsorted(users, batch.column(0).to_numpy())
        stop = offset + len(rows)
        indices[offset:stop] = np.searchsorted(items, batch.column(1).to_numpy())
        np.add.at(row_sizes, rows, 1)
        if counts:
            data[offset:stop] = batch.column(2).to_numpy()
        offset = stop
    indptr = np.r_[0, row_sizes.cumsum()]
    matrix = csr_matrix((data, indices, indptr), shape=(len(users), len(items)))
    print(f"{path.stem}: {size:,} уникальных пар.")
    return matrix


def top_indices(scores, limit):
    # Стабильная сортировка сохраняет порядок столбцов при совпадении оценок.
    return np.argsort(-scores, axis=1, kind="stable")[:, :limit]


class LatentIndex:
    def __init__(self, vectors, ids):
        self.ids = ids
        dimensions = vectors.shape[1]
        faiss.omp_set_num_threads(THREADS)
        if len(vectors) < 10_000:
            self.index = faiss.IndexFlatIP(dimensions)
        else:
            clusters = min(2048, int(np.sqrt(len(vectors)) * 2))
            self.index = faiss.IndexIVFFlat(
                faiss.IndexFlatIP(dimensions), dimensions, clusters, faiss.METRIC_INNER_PRODUCT
            )
            sample_size = min(len(vectors), 64 * clusters)
            sample = np.random.default_rng(42).choice(len(vectors), sample_size, replace=False)
            self.index.train(vectors[sample])
            self.index.nprobe = min(16, clusters)
        self.index.add(vectors)

    def search(self, queries, k):
        scores, local_ids = self.index.search(np.ascontiguousarray(queries), min(k, len(self.ids)))
        return np.where(local_ids >= 0, self.ids[local_ids], -1), scores


class ALS:
    def __init__(self, history):
        self.history = history
        self.user_tracks = np.diff(history.indptr)
        self.listeners = np.bincount(history.indices, minlength=history.shape[1])
        self.active_items = np.flatnonzero(self.listeners)
        if not len(self.active_items):
            raise ValueError("История обучения пуста")
        self.popular = self.active_items[np.argsort(-self.listeners[self.active_items], kind="stable")][:TOP_K]

        # Повторные прослушивания увеличивают вес с убывающей отдачей.
        np.log1p(history.data, out=history.data)
        history.data *= 8
        history.data += 1
        with threadpool_limits(limits=1, user_api="blas"):
            self.model = AlternatingLeastSquares(
                factors=24, iterations=10, regularization=0.1, num_threads=THREADS,
                random_state=42, use_gpu=False,
            )
            self.model.fit(history, show_progress=False)
        print(f"ALS обучен. Пользователей с историей: {np.count_nonzero(self.user_tracks):,}.")
        self.index = LatentIndex(self.model.item_factors[self.active_items], self.active_items)

    def candidates(self, rows):
        factors = self.model.user_factors[rows]
        # Повторные прослушивания в музыке допустимы. Новизна измеряется отдельно.
        als_items, als_scores = self.index.search(factors, TOP_K)
        missing = als_items < 0
        als_scores = np.where(missing, -np.inf, als_scores)
        # Популярные треки формируют независимый второй источник кандидатов.
        popular_items = np.broadcast_to(self.popular, (len(rows), len(self.popular)))
        all_items = np.concatenate([als_items, popular_items], axis=1)
        positions = np.argsort(all_items, axis=1, kind="stable")
        ordered = np.take_along_axis(all_items, positions, axis=1)
        duplicates = np.column_stack([np.zeros(len(rows), dtype=bool), ordered[:, 1:] == ordered[:, :-1]])
        keep = np.ones_like(duplicates)
        np.put_along_axis(keep, positions, ~duplicates & (ordered >= 0), axis=1)
        return als_items, als_scores, all_items, keep

    def features(self, users, items):
        preference = np.einsum("ij,ij->i", self.model.user_factors[users], self.model.item_factors[items])
        weights = np.asarray(self.history[users, items]).ravel()
        return np.column_stack([
            preference, np.log1p(self.listeners[items]), np.log1p(self.user_tracks[users]), weights,
        ]).astype(np.float32)


def batches(ids):
    for start in range(0, len(ids), BATCH):
        yield ids[start:start + BATCH]


def train_ranker(als, labels):
    rng = np.random.default_rng(42)
    features, targets = [], []
    eligible = np.flatnonzero((als.user_tracks > 0) & (np.diff(labels.indptr) > 0))
    for rows in batches(eligible):
        _, _, items, valid = als.candidates(rows)
        user_grid = np.broadcast_to(rows[:, None], items.shape)
        target = np.asarray(labels[user_grid.ravel(), items.clip(min=0).ravel()]).reshape(items.shape)
        positive = target & valid
        negative = ~target & valid & positive.any(axis=1, keepdims=True)
        priorities = np.where(negative, rng.random(items.shape), np.inf)
        selected = np.argpartition(priorities, min(4, items.shape[1]) - 1, axis=1)[:, :4]
        sample = positive.copy()
        np.put_along_axis(sample, selected, np.take_along_axis(negative, selected, axis=1) |
                          np.take_along_axis(positive, selected, axis=1), axis=1)
        if sample.any():
            features.append(als.features(user_grid[sample], items[sample]))
            targets.append(target[sample])
    if not features or np.unique(np.concatenate(targets)).size != 2:
        raise ValueError("В окне меток требуются кандидаты обоих классов.")
    training = pd.DataFrame(np.concatenate(features), columns=FEATURES)
    target = np.concatenate(targets)
    print(f"CatBoost: {len(target):,} кандидатов, положительных {target.sum():,}.")
    ranker = CatBoostClassifier(
        iterations=150, depth=6, learning_rate=0.1, loss_function="Logloss",
        random_seed=42, thread_count=THREADS, verbose=False, allow_writing_files=False,
    )
    ranker.fit(training, target)
    return ranker


def write_rows(writer, users, items, ids, scores, key, value, valid):
    row_ids = np.broadcast_to(users[:, None], items.shape)
    writer.write_table(pa.table({
        key: row_ids[valid],
        value: ids[items[valid]],
        "score": scores[valid].astype(np.float32, copy=False),
    }, schema=writer.schema))


def save_similar(als, items, path):
    active = als.active_items
    normalized = als.model.item_factors[active].copy()
    faiss.normalize_L2(normalized)
    index = LatentIndex(normalized, active)
    schema = pa.schema([("item_id_1", pa.int64()), ("item_id_2", pa.int64()), ("score", pa.float32())])
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for rows in batches(np.arange(len(active))):
            sources = active[rows]
            candidates, scores = index.search(normalized[rows], SIMILAR_K + 1)
            eligible = (candidates >= 0) & (candidates != sources[:, None])
            keep = eligible & (np.cumsum(eligible, axis=1) <= SIMILAR_K)
            write_rows(writer, items[sources], candidates, items, scores, "item_id_1", "item_id_2", keep)


class Metrics:
    def __init__(self, truth, catalog_size, listeners, train_user_count, user_count):
        self.truth = truth
        self.catalog = np.zeros(catalog_size, dtype=bool)
        self.user_count = user_count
        self.novelty = -np.log2((listeners + 1) / (train_user_count + 1))
        self.recall = self.precision = self.information = self.users_with_recs = 0

    def update(self, users, recommendations):
        recommendations = recommendations[:, :EVALUATION_K]
        valid = recommendations >= 0
        grid = np.broadcast_to(users[:, None], recommendations.shape)
        lengths = valid.sum(axis=1)
        positives = np.diff(self.truth.indptr)[users]
        indices = recommendations.clip(min=0)
        hits = (np.asarray(self.truth[grid.ravel(), indices.ravel()]).reshape(valid.shape) & valid).sum(axis=1)
        self.recall += np.sum(hits / positives)
        self.precision += np.sum(hits / lengths.clip(min=1))
        self.information += np.sum((self.novelty[indices] * valid).sum(axis=1) / lengths.clip(min=1))
        self.users_with_recs += np.count_nonzero(lengths)
        self.catalog[recommendations[valid]] = True

    def result(self):
        return {
            "Recall@10": self.recall / self.user_count,
            "Precision@10": self.precision / self.user_count,
            "Coverage@10": self.catalog.mean(),
            "Novelty@10, бит": self.information / self.user_count,
            "Доля пользователей с выдачей": self.users_with_recs / self.user_count,
        }


def recommend_and_evaluate(als, ranker, truth, users, items, output):
    pq.write_table(pa.table({
        "item_id": items[als.popular], "score": als.listeners[als.popular],
    }), output / "top_popular.parquet", compression="zstd")
    truth_counts = np.diff(truth.indptr)
    test_users = np.flatnonzero(truth_counts)
    warm_test = test_users[als.user_tracks[test_users] > 0]
    print(f"Тестовых пользователей: {len(test_users):,}, с историей до отсечки: {len(warm_test):,}.")
    metrics = {
        name: Metrics(truth, len(items), als.listeners, np.count_nonzero(als.user_tracks), len(test_users))
        for name in ("Топ популярных", "ALS", "CatBoost")
    }
    for rows in batches(test_users):
        popular = np.broadcast_to(als.popular, (len(rows), len(als.popular)))
        metrics["Топ популярных"].update(rows, popular)
    schema = pa.schema([("user_id", pa.int64()), ("item_id", pa.int64()), ("score", pa.float32())])
    with (
        pq.ParquetWriter(output / "personal_als.parquet", schema, compression="zstd") as als_writer,
        pq.ParquetWriter(output / "recommendations.parquet", schema, compression="zstd") as rank_writer,
        threadpool_limits(limits=1, user_api="blas"),
    ):
        for rows in batches(np.flatnonzero(als.user_tracks)):
            als_items, als_scores, candidates, valid = als.candidates(rows)
            grid = np.broadcast_to(rows[:, None], candidates.shape)
            features = als.features(grid[valid], candidates[valid])
            scores = np.full(candidates.shape, -np.inf, dtype=np.float32)
            scores[valid] = ranker.predict_proba(features, thread_count=THREADS)[:, 1]
            order = top_indices(scores, TOP_K)
            ranked = np.take_along_axis(candidates, order, axis=1)
            final_scores = np.take_along_axis(scores, order, axis=1)
            final_valid = np.isfinite(final_scores)
            write_rows(als_writer, users[rows], als_items, items, als_scores, "user_id", "item_id", als_items >= 0)
            write_rows(rank_writer, users[rows], ranked, items, final_scores, "user_id", "item_id", final_valid)
            test_in_batch = truth_counts[rows] > 0
            if test_in_batch.any():
                tested = rows[test_in_batch]
                metrics["ALS"].update(tested, als_items[test_in_batch])
                metrics["CatBoost"].update(tested, np.where(final_valid, ranked, -1)[test_in_batch])
    return pd.DataFrame({name: metric.result() for name, metric in metrics.items()}).T


def run_offline(directory: Path, output: Path, *, reuse_pairs=False):
    output.mkdir(parents=True, exist_ok=True)
    cache = output.parent / ".pairs"
    cache.mkdir(exist_ok=True)
    events = sql_path(directory / "events.parquet")
    items = pq.read_table(directory / "items.parquet", columns=["item_id"])["item_id"].to_numpy()
    with connect() as db:
        users = db.sql(f"SELECT DISTINCT user_id FROM read_parquet({events}) ORDER BY user_id").fetchnumpy()["user_id"]
        filters = {
            "base": (f"started_at < TIMESTAMP '{LABEL_START}'", True),
            "labels": (f"started_at >= TIMESTAMP '{LABEL_START}' AND started_at < TIMESTAMP '{TRAIN_END}'", False),
            "train": (f"started_at < TIMESTAMP '{TRAIN_END}'", True),
            "test": (f"started_at >= TIMESTAMP '{TRAIN_END}'", False),
        }

        def load(part):
            predicate, counts = filters[part]
            path = cache / f"{part}.parquet"
            if not reuse_pairs:
                path.unlink(missing_ok=True)
            return interactions_to_csr(db, events, predicate, users, items, path, counts=counts)

        base = ALS(load("base"))
        with threadpool_limits(limits=1, user_api="blas"):
            ranker = train_ranker(base, load("labels"))
        del base
        gc.collect()
        als = ALS(load("train"))
        metrics = recommend_and_evaluate(als, ranker, load("test"), users, items, output)
    print("Сохранена персональная выдача. Рассчитываем похожие треки.")
    save_similar(als, items, output / "similar.parquet")
    importance = pd.Series(ranker.get_feature_importance(), index=FEATURES, name="importance").sort_values(ascending=False)
    return metrics, importance
