# Assigned Owner: Whole Group
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26
# Team members and student IDs:
# Heaven Rimone Rezk - 223104702
# Habiba Ashraf Ahmed Ali - 223104844
# Aziza Mostafa Hassan Hussein - 223105302



# 6.2. Section TWO: Neighborhood-Based CF
# Part 2: Item-Based CF: Reliability and Prediction Stability
# Case study 1: Adjusted Cosine and Item Relationships

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.common import (
    MIN_COMMON, build_user_profiles,
    item_similarity_arrays, rank_item_neighbors,
    predict_item_based, evaluate_predictions
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "processed"
USER_RESULTS = ROOT / "results" / "section2" / "case3"
RESULTS = ROOT / "results" / "section2" / "item_based" / "case1"
RESULTS.mkdir(parents=True, exist_ok=True)

K = 10
KEYS = ["user_id", "item_id"]
DIFFERENCE_THRESHOLD = 1.0

train = pd.read_csv(DATA / "train.csv")
validation = pd.read_csv(DATA / "target_validation.csv")
test = pd.read_csv(DATA / "target_test.csv")

profiles, means = build_user_profiles(train)
item_counts = train.groupby("item_id").size()

# Include all items observed in the training dataset.
# Calculate similarities for every distinct item pair.

all_items = sorted(train["item_id"].unique())


def save(table, filename):
    table.to_csv(RESULTS / filename, index=False)


# Task 1: Item-item adjusted cosine similarity

targets, items, overlaps, scores = item_similarity_arrays(
    train, means, all_items
)

assert np.array_equal(targets, items)
assert np.nanmax(np.abs(scores)) <= 1 + 1e-12

# Cache shared results for Case study 2.

np.savez_compressed(
    RESULTS / "item_similarity_cache.npz",
    targets=targets, items=items,
    overlaps=overlaps, scores=scores
)

print("\nTask 1: Adjusted Cosine Similarity")
print("Total target items:", len(targets))
print("Total directed item pairs:", len(items) * (len(items) - 1))
print("Candidate items:", len(items))
print("Defined similarities:", np.isfinite(scores).sum())
print("TASK 1 COMPLETE")


# Task 2: Select 20 target items
# Ten frequently and ten infrequently rated items.
# Selection uses training counts and positive-neighbor availability.

positive_counts = (
    np.isfinite(scores) & (scores > 0)
).sum(axis=1)

selection = pd.DataFrame({
    "item_id": targets,
    "training_rating_count": item_counts.reindex(targets).to_numpy(),
    "positive_candidates": positive_counts
})

eligible = selection[selection["positive_candidates"] >= K]

if len(eligible) < 20:
    raise ValueError("Insufficient items with ten positive neighbors.")

popular = eligible.sort_values(
    ["training_rating_count", "item_id"],
    ascending=[False, True]
).head(10)

infrequent = eligible[
    ~eligible["item_id"].isin(popular["item_id"])
].sort_values(
    ["training_rating_count", "item_id"]
).head(10)

selected = pd.concat([
    popular.assign(popularity_group="Frequent"),
    infrequent.assign(popularity_group="Infrequent")
], ignore_index=True)

assert selected["item_id"].nunique() == 20

save(selected, "selected_target_items.csv")

print("\nTask 2: Selected Target Items")
print(selected.to_string(index=False))
print("TASK 2 COMPLETE")


# Task 3: Similarities to eligible candidate items

rows = []

for target in selected["item_id"]:
    index = np.searchsorted(targets, target)

    table = pd.DataFrame({
        "target_item": target,
        "candidate_item": items,
        "co_raters": overlaps[index],
        "adjusted_cosine": scores[index]
    })

    table = table[table["candidate_item"] != target].copy()

    table["eligible"] = (
        table["co_raters"] >= MIN_COMMON
    )

    table["defined_similarity"] = (
        table["adjusted_cosine"].notna()
    )

    rows.append(table)

selected_scores = pd.concat(rows, ignore_index=True)

save(selected_scores, "selected_item_similarity_scores.csv")

print("\nTask 3: Item Similarity Calculations")
print("Candidate comparisons:", len(selected_scores))
print("Eligible comparisons:", selected_scores["eligible"].sum())
print("Defined similarities:", selected_scores["defined_similarity"].sum())
print("TASK 3 COMPLETE")


# Task 4: Identify top-10 similar items

neighbors = rank_item_neighbors(
    targets, items, overlaps, scores, K
)

selected_neighbors = neighbors[
    neighbors["target_item"].isin(selected["item_id"])
]

assert len(selected_neighbors) == 20 * K

save(neighbors, "all_top10_item_neighbors.csv")
save(selected_neighbors, "selected_top10_item_neighbors.csv")

print("\nTask 4: Top-10 Similar Items")
print("Selected target-item neighborhoods:", len(selected_neighbors))
print(selected_neighbors.head(10).round(4).to_string(index=False))
print("TASK 4 COMPLETE")


# Task 5: Generate item-based predictions

item_predictions = predict_item_based(
    test, neighbors, profiles, means
)

item_output = test[KEYS + ["rating"]].merge(
    item_predictions, on=KEYS, validate="one_to_one"
)

item_output["absolute_error"] = abs(
    item_output["rating"] - item_output["predicted"]
)

save(item_output, "item_based_predictions.csv")

item_metrics = evaluate_predictions(test, item_predictions)

print("\nTask 5: Item-Based Predictions")
print("Requested predictions:", item_metrics["requested"])
print("Successful predictions:", item_metrics["successful"])
print("TASK 5 COMPLETE")


# Task 6: Compare with the best user-based configuration

best = pd.read_csv(
    USER_RESULTS / "best_validation_configuration.csv"
).iloc[0]

method = best["method"]
beta = int(best["beta"])
user_k = int(best["k"])

user_predictions = pd.read_csv(
    USER_RESULTS / "test_predictions.csv"
)

user_predictions = user_predictions[
    (user_predictions["method"] == method)
    & (user_predictions["beta"] == beta)
    & (user_predictions["k"] == user_k)
][KEYS + ["predicted", "used_neighbors"]].copy()

assert len(user_predictions) == len(test)

user_metrics = evaluate_predictions(test, user_predictions)

metrics = pd.DataFrame([
    {
        "approach": "User-Based",
        "method": method, "beta": beta, "k": user_k,
        **user_metrics
    },
    {
        "approach": "Item-Based",
        "method": "adjusted_cosine", "beta": 0, "k": K,
        **item_metrics
    }
])

save(metrics, "prediction_metrics_comparison.csv")

comparison = test[KEYS + ["rating"]].merge(
    user_predictions.rename(columns={
        "predicted": "user_prediction",
        "used_neighbors": "user_neighbors"
    }),
    on=KEYS, validate="one_to_one"
).merge(
    item_predictions.rename(columns={
        "predicted": "item_prediction",
        "used_neighbors": "item_neighbors"
    }),
    on=KEYS, validate="one_to_one"
)

save(comparison, "paired_predictions.csv")

common = comparison.dropna(
    subset=["user_prediction", "item_prediction"]
).copy()

common_metrics = pd.DataFrame([
    {
        "approach": approach,
        **evaluate_predictions(
            common,
            common[KEYS + [column]].rename(
                columns={column: "predicted"}
            )
        ),
        "share_of_original_test": 100 * len(common) / len(test)
    }
    for approach, column in [
        ("User-Based", "user_prediction"),
        ("Item-Based", "item_prediction")
    ]
])

save(common_metrics, "common_support_metrics.csv")

print("\nTask 6: User-Based vs Item-Based")
print(metrics.round(4).to_string(index=False))
print("\nCommon-support comparison:")
print(common_metrics.round(4).to_string(index=False))
print("TASK 6 COMPLETE")


# Task 7: Substantially different predictions
# Team criterion: absolute prediction difference >= 1 rating point.

common["prediction_difference"] = abs(
    common["user_prediction"] - common["item_prediction"]
)

common["user_error"] = abs(
    common["rating"] - common["user_prediction"]
)

common["item_error"] = abs(
    common["rating"] - common["item_prediction"]
)

different = common[
    common["prediction_difference"] >= DIFFERENCE_THRESHOLD
].sort_values("prediction_difference", ascending=False)

cases = different.head(5).copy()
cases.insert(0, "case_id", range(1, len(cases) + 1))

save(different, "substantially_different_predictions.csv")
save(cases, "prediction_difference_cases.csv")

print("\nTask 7: Substantially Different Predictions")
print("Qualifying cases:", len(different))
print(cases.round(4).to_string(index=False))
print("TASK 7 COMPLETE")


# Task 8: Explain differences using actual neighborhood evidence

user_rankings = pd.read_csv(
    USER_RESULTS / f"neighbors_{method}_k{user_k}.csv"
)

details = []
summary = []

for case in cases.itertuples(index=False):
    u, item = case.user_id, case.item_id

    u_neighbors = user_rankings[
        user_rankings["target_user"] == u
    ]

    i_neighbors = neighbors[
        neighbors["target_item"] == item
    ]

    user_overlaps = []
    item_overlaps = []

    for n in u_neighbors.itertuples(index=False):
        v = n.neighbor_user

        if item not in profiles[v]:
            continue

        rating = profiles[v][item]

        baseline = (
            n.neighbor_common_mean if method == "pcc"
            else means[v] if method == "mcs"
            else 0.0
        )

        user_overlaps.append(n.co_rated_items)

        details.append({
            "case_id": case.case_id,
            "approach": "User-Based",
            "neighbor_id": v,
            "rank": n.rank,
            "rating": rating,
            "centering_mean": baseline,
            "rating_deviation": rating - baseline,
            "similarity": n.similarity,
            "common_observations": n.co_rated_items
        })

    for n in i_neighbors.itertuples(index=False):
        j = n.neighbor_item

        if j not in profiles[u]:
            continue

        rating = profiles[u][j]
        item_overlaps.append(n.co_raters)

        details.append({
            "case_id": case.case_id,
            "approach": "Item-Based",
            "neighbor_id": j,
            "rank": n.rank,
            "rating": rating,
            "centering_mean": means[u],
            "rating_deviation": rating - means[u],
            "similarity": n.similarity,
            "common_observations": n.co_raters
        })

    assert len(user_overlaps) == case.user_neighbors
    assert len(item_overlaps) == case.item_neighbors

    summary.append({
        "case_id": case.case_id,
        "user_id": u,
        "item_id": item,
        "user_mean": means[u],
        "user_training_ratings": len(profiles[u]),
        "item_training_ratings": item_counts.loc[item],
        "user_prediction": case.user_prediction,
        "item_prediction": case.item_prediction,
        "user_error": case.user_error,
        "item_error": case.item_error,
        "user_neighbors_used": len(user_overlaps),
        "item_neighbors_used": len(item_overlaps),
        "mean_user_neighbor_co_ratings": np.mean(user_overlaps),
        "mean_item_neighbor_co_raters": np.mean(item_overlaps)
    })

save(pd.DataFrame(details), "case_neighborhood_evidence.csv")
case_summary = pd.DataFrame(summary)
save(case_summary, "case_explanation_summary.csv")

explanation = [
    "CASE STUDY 1: ITEM RELATIONSHIPS AND PREDICTION DIFFERENCES",
    "",
    "User-based predictions use other users' ratings.",
    "Item-based predictions use the target user's own ratings "
    "on similar items, centered around that user's mean.",
    "Different contributors, similarity weights and rating "
    "deviations can therefore produce different predictions.",
    ""
]

for row in case_summary.itertuples(index=False):
    better = (
        "User-Based" if row.user_error < row.item_error
        else "Item-Based" if row.item_error < row.user_error
        else "Neither"
    )

    explanation.append(
        f"Case {row.case_id}: User {row.user_id}, Item {row.item_id}. "
        f"User mean={row.user_mean:.4f}. "
        f"User-Based used {row.user_neighbors_used} neighbors "
        f"and predicted {row.user_prediction:.4f}; "
        f"Item-Based used {row.item_neighbors_used} similar items "
        f"and predicted {row.item_prediction:.4f}. "
        f"Lower absolute error: {better}. "
        f"Mean user-neighbor overlap="
        f"{row.mean_user_neighbor_co_ratings:.2f} items; "
        f"mean item-neighbor overlap="
        f"{row.mean_item_neighbor_co_raters:.2f} users. "
        "See the detailed ratings, deviations and weights "
        "in case_neighborhood_evidence.csv."
    )

explanation.append(
    "\nOverlap counts have different units in the two approaches "
    "and do not establish causation by themselves."
)

(RESULTS / "prediction_difference_explanation.txt").write_text(
    "\n".join(explanation), encoding="utf-8"
)

print("\nTask 8: Neighborhood Evidence")
print(case_summary.round(4).to_string(index=False))
print("TASK 8 COMPLETE")


# Performance comparison plot

fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))

for ax, metric in zip(axes, ["MAE", "RMSE", "Coverage"]):
    ax.bar(metrics["approach"], metrics[metric],
           color=["steelblue", "darkorange"])

    ax.set_title(metric)
    ax.set_ylabel("Coverage (%)" if metric == "Coverage" else metric)

    if metric == "Coverage":
        ax.set_ylim(0, 100)

fig.tight_layout()
fig.savefig(RESULTS / "user_vs_item_based.png", dpi=300)
plt.close(fig)

print("\nCASE STUDY 1 COMPLETE")

