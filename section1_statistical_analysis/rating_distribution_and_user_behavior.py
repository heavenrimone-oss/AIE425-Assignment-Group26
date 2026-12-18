# Assigned Owner: Heaven Rimone Rezk - 223104702
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26




# 6.1. Section ONE: Statistical Analysis and Rating Reliability
# Part 1: Rating Distribution and User Behavior

from pathlib import Path
from itertools import combinations
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.common import (
    observed_rating_statistics,
    pearson_correlation,
    jaccard_similarity
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "processed"
RESULTS = ROOT / "results" / "section1" / "part1"
RESULTS.mkdir(parents=True, exist_ok=True)

ratings = pd.read_csv(DATA / "clean_ratings.csv")
train = pd.read_csv(DATA / "train.csv")


def save_table(table, filename, index=False):
    table.to_csv(RESULTS / filename, index=index)


# Task 1: Observed ratings, average ratings and global rating distribution

def rating_statistics(data, prefix):
    users = observed_rating_statistics(data, "user_id")
    items = observed_rating_statistics(data, "item_id")

    distribution = data["rating"].value_counts().reindex(
        range(1, 6), fill_value=0
    ).to_frame("rating_count")

    distribution.index.name = "rating"
    distribution["percentage"] = 100 * distribution["rating_count"] / len(data)

    assert users["rating_count"].sum() == items["rating_count"].sum() == len(data)
    assert distribution["rating_count"].sum() == len(data)

    for name, table in [("user_statistics", users),
                        ("item_statistics", items),
                        ("rating_distribution", distribution)]:
        save_table(table, f"{prefix}_{name}.csv", index=True)

    print(f"\n{prefix.upper()} DATASET")
    print("Observed ratings:", len(data))
    print(users.head().round(2))
    print(items.head().round(2))
    print(distribution.round(2))
    return users, items, distribution


full_users, full_items, full_distribution = rating_statistics(ratings, "full")
users, items, train_distribution = rating_statistics(train, "train")

print("\nTASK 1 COMPLETE")


# Task 2: Rating matrix sparsity and density

m, n = len(full_users), len(full_items)
assert len(users) == m and len(items) == n
possible = m * n
rows = []

for name, data in [("Full Dataset", ratings), ("Training Dataset", train)]:
    density = 100 * len(data) / possible
    rows.append({
        "dataset": name, "users": m, "items": n,
        "possible_ratings": possible, "observed_ratings": len(data),
        "density": density, "sparsity": 100 - density
    })

density_results = pd.DataFrame(rows)
save_table(density_results, "density_sparsity.csv")
print(density_results.round(2).to_string(index=False))
print("\nTASK 2 COMPLETE")


# Task 3: Rating frequency distribution and its shape

plt.figure(figsize=(8, 5))
plt.bar(full_distribution.index, full_distribution["rating_count"])
plt.title("Rating Frequency Distribution (Full Dataset)")
plt.xlabel("Rating")
plt.ylabel("Frequency")
plt.xticks(range(1, 6))
plt.tight_layout()
plt.savefig(RESULTS / "rating_frequency_distribution.png", dpi=300)
plt.close()

freq = full_distribution["rating_count"].to_numpy()
peak = int(full_distribution["rating_count"].idxmax())
positive_share = full_distribution.loc[[4, 5], "percentage"].sum()

if np.all(np.diff(freq) >= 0) and freq[-1] > freq[0]:
    shape = "Increasing J-shaped pattern"
elif (np.all(np.diff(freq[:3]) <= 0)
      and np.all(np.diff(freq[2:]) >= 0)
      and freq[0] > freq[2] and freq[-1] > freq[2]):
    shape = "U-shaped pattern"
else:
    shape = f"Other distribution: peak at rating {peak}"

shape_note = f"{shape}; ratings 4 and 5 account for {positive_share:.2f}%."
save_table(pd.DataFrame([{
    "distribution_shape": shape, "peak_rating": peak,
    "ratings_4_and_5_percentage": positive_share
}]), "distribution_shape.csv")

print(shape_note)
print("\nTASK 3 COMPLETE")


# Task 4: Top 10% most frequently rated items
# Round up; resolve equal rating counts by item ID.

rows = []
for prefix, stats, data in [
    ("full", full_items, ratings), ("train", items, train)
]:
    top = stats.reset_index().sort_values(
        ["rating_count", "item_id"], ascending=[False, True]
    ).head(math.ceil(0.10 * len(stats)))

    count = int(top["rating_count"].sum())
    save_table(top, f"{prefix}_top_10_percent_items.csv")
    rows.append({
        "dataset": prefix, "top_items": len(top),
        "their_ratings": count,
        "percentage_of_all_ratings": 100 * count / len(data)
    })

top_results = pd.DataFrame(rows)
save_table(top_results, "top_items_summary.csv")
print(top_results.round(2).to_string(index=False))
print("\nTASK 4 COMPLETE")


# Task 5: Strict, moderate and generous raters
# Training data; explicitly defined team criteria.
# Strict: mean < 3
# Moderate: 3 <= mean < 4
# Generous: mean >= 4

users = users.copy()
users["category"] = np.where(
    users["average_rating"] < 3, "Strict",
    np.where(users["average_rating"] < 4, "Moderate", "Generous")
)

save_table(users, "user_categories.csv", index=True)
print("Strict < 3; Moderate [3, 4); Generous >= 4")
print("\nTASK 5 COMPLETE")


# Task 6: User proportions and comparison of rating activity

summary = users.groupby("category").agg(
    users=("rating_count", "size"),
    total_ratings=("rating_count", "sum"),
    mean_activity=("rating_count", "mean"),
    median_activity=("rating_count", "median"),
    mean_rating=("average_rating", "mean")
).reindex(["Strict", "Moderate", "Generous"])

summary[["users", "total_ratings"]] = summary[
    ["users", "total_ratings"]
].fillna(0).astype(int)

summary["percentage"] = 100 * summary["users"] / len(users)
assert summary["users"].sum() == len(users)

save_table(summary, "user_category_summary.csv", index=True)

activity_note = (
    f"Highest mean activity: {summary['mean_activity'].idxmax()}; "
    f"highest median activity: {summary['median_activity'].idxmax()}."
)

print(summary.round(2))
print(activity_note)
print("\nTASK 6 COMPLETE")


# Task 7: Rating activity versus average ratings

x, y = users["rating_count"], users["average_rating"]
r = pearson_correlation(x, y)

plt.figure(figsize=(8, 5))
plt.scatter(x, y, alpha=0.35, s=12)
plt.title(f"Training: Rating Activity vs Average Rating (r={r:.3f})")
plt.xlabel("Number of Observed Ratings per User")
plt.ylabel("Average Rating per User")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(RESULTS / "activity_vs_average_rating.png", dpi=300)
plt.close()

if math.isfinite(r):
    direction = "positive" if r > 0 else "negative" if r < 0 else "zero"
    strength = "weak" if abs(r) < 0.3 else "moderate" if abs(r) < 0.7 else "strong"
    correlation_note = f"Pearson r={r:.4f}: {strength} {direction} linear association."
else:
    correlation_note = "Pearson correlation is undefined."

save_table(pd.DataFrame([{
    "pearson_correlation": r, "interpretation": correlation_note
}]), "activity_rating_correlation.csv")

print(correlation_note)
print("\nTASK 7 COMPLETE")



# Task 8: Three users with similar average ratings
# but substantially different rating histories

candidates = users[
    (users["rating_count"] >= 20)
    & ((users["average_rating"] - 4.0).abs() <= 0.025)
].reset_index().sort_values(
    ["rating_count", "user_id"],
    ascending=[False, True]
).head(200)

ids = candidates["user_id"].tolist()

profiles = {
    uid: dict(zip(group["item_id"], group["rating"]))
    for uid, group in train[train["user_id"].isin(ids)].groupby("user_id")
}

histories = {uid: set(profile) for uid, profile in profiles.items()}

# Calculate pairwise statistics once
pair_stats = {}

for u, v in combinations(ids, 2):
    common = histories[u] & histories[v]

    if len(common) < 5:
        continue

    pair_stats[(u, v)] = {
        "user_1": u,
        "user_2": v,
        "mean_difference": abs(
            users.loc[u, "average_rating"]
            - users.loc[v, "average_rating"]
        ),
        "common_items": len(common),
        "union_items": len(histories[u] | histories[v]),
        "jaccard_similarity": jaccard_similarity(
            histories[u], histories[v]
        ),
        "mean_absolute_difference_on_common_items": np.mean([
            abs(profiles[u][i] - profiles[v][i])
            for i in common
        ])
    }

# Select three users with different preferences
best_group, best_score = None, None

for group in combinations(ids, 3):
    pairs = list(combinations(group, 2))

    if not all(pair in pair_stats for pair in pairs):
        continue

    stats = [pair_stats[pair] for pair in pairs]

    mad = [
        s["mean_absolute_difference_on_common_items"]
        for s in stats
    ]

    score = (
        min(mad),
        sum(mad) / 3,
        -max(s["jaccard_similarity"] for s in stats),
        min(s["common_items"] for s in stats),
        -max(s["mean_difference"] for s in stats)
    )

    if best_score is None or score > best_score:
        best_group, best_score = group, score

if best_group is None:
    raise ValueError("No suitable group of three users found.")

selected = list(best_group)
selected_stats = users.loc[selected]

comparison = pd.DataFrame([
    pair_stats[pair]
    for pair in combinations(selected, 2)
])

assert comparison["mean_difference"].max() <= 0.05 + 1e-12
assert comparison["common_items"].min() >= 5

save_table(selected_stats, "similar_average_users.csv", index=True)

save_table(
    train[train["user_id"].isin(selected)],
    "selected_user_rating_histories.csv"
)

save_table(comparison, "similar_average_user_comparison.csv")

history_note = (
    f"Selected users: {selected}. "
    f"Minimum pairwise common items: "
    f"{comparison['common_items'].min()}. "
    f"Mean pairwise MAD: "
    f"{comparison['mean_absolute_difference_on_common_items'].mean():.4f}. "
    f"Maximum pairwise Jaccard: "
    f"{comparison['jaccard_similarity'].max():.4f}. "
    "Similar average ratings do not necessarily imply similar preferences."
)

print(selected_stats.round(2))
print(comparison.round(4).to_string(index=False))
print(history_note)
print("\nTASK 8 COMPLETE")


# Analytical Questions: Q 1.1, Q 1.2 and Q 1.3

example_r = pearson_correlation([5, 1], [1, 5])

analysis = (
    f"Q 1.1: No. A J-shaped distribution does not establish user agreement. "
    f"Our dataset: {shape_note} "
    f"The selected users have nearly equal means. {history_note}\n\n"

    f"Q 1.2: User A rates two shared items (5, 1), while User B rates "
    f"them (1, 5). Both means are 3, but Pearson correlation is {example_r:.1f}. "
    "Collaborative filtering must consider item-level preferences.\n\n"

    "Q 1.3: A mean of 5.0 from two users is not necessarily more reliable "
    "than 4.3 from 500 users. A larger sample generally provides a more "
    "stable estimate under comparable independent sampling. "
    "Neither mean nor sample size alone establishes true quality or absence of bias.\n\n"

    f"Task 6: {activity_note}\n"
    f"Task 7: {correlation_note} Correlation does not imply causation.\n"
    f"Task 8: {history_note}\n"
)

(RESULTS / "analytical_questions.txt").write_text(analysis, encoding="utf-8")

print("\nANALYTICAL QUESTIONS SAVED")
print("\nSECTION 1 - PART 1 COMPLETE")

