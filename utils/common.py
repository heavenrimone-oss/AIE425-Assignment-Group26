# Assigned Owner: Whole Group
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26
# Team members and student IDs:
# Heaven Rimone Rezk - 223104702
# Habiba Ashraf Ahmed Ali - 223104844
# Aziza Mostafa Hassan Hussein - 223105302


# Shared Functions - AIE425 Assignment 1

import math
import numpy as np
import pandas as pd


def evaluate_predictions(observations, predictions):

    keys = ["user_id", "item_id"]

    if observations.duplicated(keys).any():
        raise ValueError("Duplicate evaluation observations.")

    if predictions.duplicated(keys).any():
        raise ValueError("Duplicate predictions.")

    expected = set(
        observations[keys].itertuples(index=False, name=None)
    )

    supplied = set(
        predictions[keys].itertuples(index=False, name=None)
    )

    if not supplied.issubset(expected):
        raise ValueError("Unexpected evaluation pairs.")

    evaluation = observations[keys + ["rating"]].merge(
        predictions[keys + ["predicted"]],
        on=keys,
        how="left",
        validate="one_to_one"
    )

    requested = len(evaluation)
    successful = 0
    absolute_error_sum = squared_error_sum = 0.0

    for row in evaluation.itertuples(index=False):

        predicted = row.predicted

        if pd.isna(predicted) or not math.isfinite(predicted):
            continue

        error = row.rating - predicted

        absolute_error_sum += abs(error)
        squared_error_sum += error ** 2
        successful += 1

    mae = (
        absolute_error_sum / successful
        if successful else float("nan")
    )

    rmse = (
        math.sqrt(squared_error_sum / successful)
        if successful else float("nan")
    )

    coverage = (
        100 * successful / requested
        if requested else float("nan")
    )

    return {
        "requested": requested,
        "successful": successful,
        "MAE": mae,
        "RMSE": rmse,
        "Coverage": coverage
    }


def observed_rating_statistics(data, key):
    """Counts and means of observed ratings only."""

    grouped = data.groupby(key)["rating"]
    counts = grouped.count()

    return pd.DataFrame({
        "rating_count": counts,
        "average_rating": grouped.sum() / counts
    })


def pearson_correlation(x, y):
    """Pearson correlation on aligned observations."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.shape != y.shape or x.ndim != 1:
        raise ValueError(
            "Pearson requires equally sized 1-D vectors."
        )

    if len(x) < 2:
        return float("nan")

    a = x - x.sum() / len(x)
    b = y - y.sum() / len(y)

    denominator = math.sqrt(
        float(np.sum(a ** 2) * np.sum(b ** 2))
    )

    return (
        float(np.sum(a * b) / denominator)
        if denominator else float("nan")
    )


def jaccard_similarity(a, b):
    """Jaccard similarity on sets of observed item IDs."""

    union = a | b

    return (
        len(a & b) / len(union)
        if union else float("nan")
    )

# Shared functions for co-rated items and cosine similarity

MIN_COMMON = 3


def common_rating_vectors(a, b):
    """Extract aligned ratings on common observed items."""
    common = sorted(a.keys() & b.keys())

    x = np.array([a[i] for i in common], dtype=float)
    y = np.array([b[i] for i in common], dtype=float)

    return x, y, len(common)


def cosine_of_vectors(x, y):
    """Calculate cosine similarity from scratch."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    denominator = math.sqrt(
        float(np.sum(x ** 2) * np.sum(y ** 2))
    )

    return (
        float(np.sum(x * y) / denominator)
        if denominator else float("nan")
    )

# Shared functions for User-Based Collaborative Filtering

USER_METHODS = ("raw_cosine", "mcs", "pcc")


def build_user_profiles(data):
    profiles = {
        uid: dict(zip(group["item_id"], group["rating"]))
        for uid, group in data.groupby("user_id")
    }

    means = {
        uid: sum(profile.values()) / len(profile)
        for uid, profile in profiles.items()
    }

    return profiles, means


def user_similarity_table(profiles, means, targets):
    """Calculate raw cosine, mean-centered cosine and PCC efficiently.

    The calculations use only co-rated items, exactly as the scalar
    definitions do.  A sparse user-item matrix plus NumPy vectorization
    avoids repeatedly sorting Python sets for every user pair.
    """
    from scipy.sparse import csr_matrix

    user_ids = list(profiles)
    user_to_row = {uid: row for row, uid in enumerate(user_ids)}
    item_ids = sorted({item for profile in profiles.values() for item in profile})
    item_to_col = {iid: col for col, iid in enumerate(item_ids)}

    data, row_idx, col_idx = [], [], []
    for uid, profile in profiles.items():
        r = user_to_row[uid]
        for iid, rating in profile.items():
            row_idx.append(r)
            col_idx.append(item_to_col[iid])
            data.append(float(rating))

    matrix = csr_matrix(
        (np.asarray(data, dtype=float), (row_idx, col_idx)),
        shape=(len(user_ids), len(item_ids)),
    )

    rows = []
    all_rows = np.arange(len(user_ids))
    user_means = np.asarray([means[uid] for uid in user_ids], dtype=float)

    for u in targets:
        target_row = user_to_row[u]
        target_profile = profiles[u]
        target_items = np.fromiter(target_profile.keys(), dtype=int)
        columns = np.fromiter(
            (item_to_col[iid] for iid in target_items), dtype=int
        )
        x = np.asarray([target_profile[iid] for iid in target_items], dtype=float)

        # Dense only for this target's rated items (at most a few hundred
        # columns), not for the complete user-item matrix.
        block = matrix[:, columns].toarray()
        observed = block > 0
        overlap = observed.sum(axis=1).astype(int)

        sum_y = block.sum(axis=1)
        sum_y2 = np.square(block).sum(axis=1)
        sum_x = observed @ x
        sum_x2 = observed @ np.square(x)
        sum_xy = block @ x

        raw_den = np.sqrt(sum_x2 * sum_y2)
        raw = np.divide(
            sum_xy, raw_den, out=np.full(len(user_ids), np.nan),
            where=(raw_den > 0),
        )

        centered_x2 = np.square(x - means[u])
        centered_y = block - user_means[:, None]
        centered_y = np.where(observed, centered_y, 0.0)
        mcs_num = centered_y @ (x - means[u])
        mcs_x2 = observed @ centered_x2
        mcs_y2 = np.square(centered_y).sum(axis=1)
        mcs_den = np.sqrt(mcs_x2 * mcs_y2)
        mcs = np.divide(
            mcs_num, mcs_den, out=np.full(len(user_ids), np.nan),
            where=(mcs_den > 0),
        )

        safe_n = np.maximum(overlap, 1)
        pcc_num = sum_xy - (sum_x * sum_y / safe_n)
        pcc_x2 = sum_x2 - np.square(sum_x) / safe_n
        pcc_y2 = sum_y2 - np.square(sum_y) / safe_n
        pcc_den = np.sqrt(np.maximum(pcc_x2, 0) * np.maximum(pcc_y2, 0))
        pcc = np.divide(
            pcc_num, pcc_den, out=np.full(len(user_ids), np.nan),
            where=(pcc_den > 0),
        )

        valid = overlap >= MIN_COMMON
        raw[~valid] = np.nan
        mcs[~valid] = np.nan
        pcc[~valid] = np.nan
        neighbor_common_mean = np.divide(
            sum_y, overlap, out=np.full(len(user_ids), np.nan),
            where=(overlap > 0),
        )
        neighbor_common_mean[~valid] = np.nan

        for row in all_rows:
            v = user_ids[row]
            if v == u:
                continue
            rows.append((
                u, v, int(overlap[row]), raw[row], mcs[row], pcc[row],
                neighbor_common_mean[row]
            ))

    return pd.DataFrame(rows, columns=[
        "target_user", "neighbor_user", "co_rated_items",
        "raw_cosine", "mcs", "pcc", "neighbor_common_mean"
    ])


def rank_neighbors(similarities, method, k):
    """Select up to k positive, defined similarities per target."""
    ranked = similarities[
        np.isfinite(similarities[method])
        & (similarities[method] > 0)
    ].copy()

    ranked = ranked.sort_values(
        ["target_user", method, "neighbor_user"],
        ascending=[True, False, True]
    )

    ranked = ranked.groupby("target_user").head(k).copy()
    ranked["rank"] = ranked.groupby("target_user").cumcount() + 1
    ranked["similarity"] = ranked[method]

    return ranked


def predict_user_based(observations, neighbors, profiles, means, method):
    """Predict using the selected global neighborhood."""
    neighborhoods = {
        uid: list(group.itertuples(index=False))
        for uid, group in neighbors.groupby("target_user")
    }

    rows = []

    for u, item in observations[["user_id", "item_id"]].itertuples(
        index=False, name=None
    ):
        numerator = denominator = 0.0
        used = []

        for neighbor in neighborhoods.get(u, []):
            v = neighbor.neighbor_user

            if item not in profiles[v]:
                continue

            value = profiles[v][item]
            weight = neighbor.similarity

            if method == "mcs":
                value -= means[v]

            elif method == "pcc":
                value -= neighbor.neighbor_common_mean

            numerator += weight * value
            denominator += abs(weight)
            used.append(v)

        predicted = np.nan

        if denominator > 0:
            predicted = numerator / denominator

            if method != "raw_cosine":
                predicted += means[u]

        rows.append((u, item, predicted, len(used)))

    return pd.DataFrame(rows, columns=[
        "user_id", "item_id", "predicted", "used_neighbors"
    ])

# Shared functions for Significance Weighting

BETAS = (5, 10, 20, 40)


def discount_factor(overlap, beta):
    """Lecture 8: Discount Factor."""
    if beta <= 0:
        raise ValueError("Beta must be positive.")

    return np.minimum(overlap, beta) / beta


def discounted_similarity(similarity, overlap, beta):
    """Lecture 8: Discounted Similarity."""
    return similarity * discount_factor(overlap, beta)


def rank_discounted_neighbors(similarities, method, k, beta=0):
    """Reuse neighbor ranking before or after discounting."""

    table = similarities.copy()
    table["original_similarity"] = table[method]

    # beta=0 denotes the original, undiscounted baseline.
    table["discount_factor"] = (
        discount_factor(table["co_rated_items"], beta)
        if beta > 0 else 1.0
    )

    if beta > 0:
        table[method] = discounted_similarity(
            table[method], table["co_rated_items"], beta
        )

    ranked = rank_neighbors(table, method, k)
    ranked["beta"] = beta

    return ranked

# Shared validation selection criterion

def coverage_aware_loss(metrics, missing_penalty=4.0):
    """Validation selection loss with a fixed 4-point missing-prediction penalty.

    Predictions are intentionally evaluated as produced (not clipped to [1, 5]).
    Therefore, 4.0 is a chosen penalty for an unavailable prediction, not a
    mathematical upper bound on every possible absolute prediction error.
    """
    requested = metrics["requested"]
    successful = metrics["successful"]

    if requested == 0:
        return float("nan")

    error = metrics["MAE"] * successful if successful else 0.0
    missing = requested - successful

    return (error + missing_penalty * missing) / requested

# Shared Functions for Item-Based Collaborative Filtering

from scipy.sparse import csr_matrix


def item_similarity_arrays(train, means, target_items):
    """Adjusted cosine using observed, user-centered ratings."""

    users = pd.Index(sorted(train["user_id"].unique()))
    items = pd.Index(sorted(train["item_id"].unique()))
    target_items = np.array(sorted(set(target_items)))

    row = users.get_indexer(train["user_id"])
    col = items.get_indexer(train["item_id"])
    shape = (len(users), len(items))

    values = (
        train["rating"].to_numpy(dtype=float)
        - train["user_id"].map(means).to_numpy(dtype=float)
    )

    centered = csr_matrix((values, (row, col)), shape=shape)

    observed = csr_matrix(
        (np.ones(len(train), dtype=np.int32), (row, col)),
        shape=shape
    )

    squared = centered.copy()
    squared.data **= 2

    target_indices = items.get_indexer(target_items)

    if (target_indices < 0).any():
        raise ValueError("Target item absent from training.")

    overlaps = np.zeros(
        (len(target_items), len(items)), dtype=np.int32
    )

    scores = np.full(
        (len(target_items), len(items)), np.nan
    )

    # Block processing limits temporary memory consumption.

    for start in range(0, len(target_items), 64):
        end = min(start + 64, len(target_items))
        idx = target_indices[start:end]

        common = (observed[:, idx].T @ observed).toarray()

        numerator = (centered[:, idx].T @ centered).toarray()

        norm_a = (squared[:, idx].T @ observed).toarray()
        norm_b = (observed[:, idx].T @ squared).toarray()

        denominator = np.sqrt(norm_a * norm_b)

        np.divide(
            numerator, denominator,
            out=scores[start:end],
            where=(common >= MIN_COMMON) & (denominator > 0)
        )

        overlaps[start:end] = common

    scores[np.arange(len(target_items)), target_indices] = np.nan

    return target_items, items.to_numpy(), overlaps, scores


def rank_item_neighbors(targets, items, overlaps, scores, k, beta=0):
    """Select positive item similarities, optionally discounted."""

    rows = []

    for index, target in enumerate(targets):

        original = scores[index]
        common = overlaps[index]

        factors = (
            discount_factor(common, beta)
            if beta > 0 else np.ones(len(items))
        )

        weights = original * factors

        eligible = np.flatnonzero(
            np.isfinite(weights)
            & (weights > 0)
            & (items != target)
        )

        order = np.lexsort(
            (items[eligible], -weights[eligible])
        )

        selected = eligible[order[:k]]

        for rank, j in enumerate(selected, start=1):
            rows.append((
                target, items[j], common[j],
                original[j], factors[j], weights[j], rank, beta
            ))

    return pd.DataFrame(rows, columns=[
        "target_item", "neighbor_item", "co_raters",
        "adjusted_cosine", "discount_factor",
        "similarity", "rank", "beta"
    ])


def predict_item_based(observations, neighbors, profiles, means):
    """Predict using similarity-weighted user-centered ratings."""

    neighborhoods = {
        item: list(group.itertuples(index=False))
        for item, group in neighbors.groupby("target_item")
    }

    rows = []

    for u, item in observations[["user_id", "item_id"]].itertuples(
        index=False, name=None
    ):
        numerator = denominator = 0.0
        used = 0

        for neighbor in neighborhoods.get(item, []):
            j = neighbor.neighbor_item

            if j not in profiles[u]:
                continue

            deviation = profiles[u][j] - means[u]
            weight = neighbor.similarity

            numerator += weight * deviation
            denominator += abs(weight)
            used += 1

        predicted = (
            means[u] + numerator / denominator
            if denominator > 0 else np.nan
        )

        rows.append((u, item, predicted, used))

    return pd.DataFrame(rows, columns=[
        "user_id", "item_id", "predicted", "used_neighbors"
    ])

# ==================================================
# Section THREE - Shared Clustering Functions
# ==================================================

def squared_distances(X, Y):

    return np.sum(
        (X[:, None, :] - Y[None, :, :]) ** 2,
        axis=2
    )


def kmeans_from_scratch(
    X, K, seed=425, n_init=5, max_iter=300
):

    X = np.asarray(X, dtype=float)

    unique_points = np.unique(X, axis=0)

    if not 2 <= K <= len(unique_points):
        raise ValueError("Invalid number of clusters.")

    rng = np.random.default_rng(seed)

    best = None

    for _ in range(n_init):

        # Step 1: Initialize distinct centroids.

        centers = unique_points[
            rng.choice(
                len(unique_points),
                K,
                replace=False
            )
        ].copy()

        previous = None

        for iteration in range(1, max_iter + 1):

            # Step 2: Assign users to the nearest centroid.

            d2 = squared_distances(X, centers)

            labels = np.argmin(d2, axis=1)

            sizes = np.bincount(
                labels, minlength=K
            )

            # Handle empty clusters explicitly.

            for c in np.flatnonzero(sizes == 0):

                errors = d2[
                    np.arange(len(X)), labels
                ]

                candidates = np.where(
                    sizes[labels] > 1,
                    errors,
                    -np.inf
                )

                i = int(np.argmax(candidates))

                sizes[labels[i]] -= 1

                labels[i] = c

                sizes[c] += 1

            # Step 3: Update cluster centroids.

            centers = np.array([
                X[labels == c].mean(axis=0)
                for c in range(K)
            ])

            # Step 4: Check convergence.

            if (
                previous is not None
                and np.array_equal(labels, previous)
            ):
                break

            previous = labels.copy()

        else:
            continue

        # Within-Cluster Sum of Squares.

        wcss = float(
            np.sum(
                (X - centers[labels]) ** 2
            )
        )

        # Retain the initialization with minimum WCSS.

        if best is None or wcss < best[2]:

            best = (
                labels.copy(),
                centers.copy(),
                wcss,
                iteration
            )

    if best is None:
        raise RuntimeError("K-means did not converge.")

    return best


def silhouette_from_scratch(
    X, labels, block_size=128
):

    X = np.asarray(X, dtype=float)

    labels = np.asarray(labels, dtype=int)

    K = len(np.unique(labels))

    sizes = np.bincount(
        labels, minlength=K
    )

    scores = np.zeros(len(X))

    # Block processing avoids storing the full
    # user-to-user distance matrix.

    for start in range(0, len(X), block_size):

        stop = min(start + block_size, len(X))

        D = np.sqrt(
            squared_distances(X[start:stop], X)
        )

        sums = np.column_stack([
            D[:, labels == c].sum(axis=1)
            for c in range(K)
        ])

        own = labels[start:stop]

        idx = np.arange(stop - start)

        # a(i): Mean distance within own cluster.

        a = np.divide(
            sums[idx, own],
            sizes[own] - 1,
            out=np.zeros(stop - start),
            where=sizes[own] > 1
        )

        # b(i): Minimum mean distance
        # to another cluster.

        averages = sums / sizes

        averages[idx, own] = np.inf

        b = averages.min(axis=1)

        denominator = np.maximum(a, b)

        # Silhouette of singleton clusters is zero.

        scores[start:stop] = np.divide(
            b - a,
            denominator,
            out=np.zeros(stop - start),
            where=(
                (denominator > 0)
                & (sizes[own] > 1)
            )
        )

    return float(scores.mean()), scores

