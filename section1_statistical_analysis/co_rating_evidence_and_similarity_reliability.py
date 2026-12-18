# Assigned Owner: Habiba Ashraf Ahmed Ali - 223104844
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26




# 6.1. Section ONE: Statistical Analysis and Rating Reliability
# Part 2: Co-Rating Evidence and Similarity Reliability

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.common import (
    MIN_COMMON,
    common_rating_vectors,
    cosine_of_vectors,
    jaccard_similarity
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "processed"
RESULTS = ROOT / "results" / "section1" / "part2"
PART1 = ROOT / "results" / "section1" / "part1"
RESULTS.mkdir(parents=True, exist_ok=True)

LOW_MAX = 5
HIGH_MIN = 30
HIGH_COSINE = 0.95
LOW_JACCARD = 0.10
HIGH_JACCARD = 0.50
HIGH_AGREEMENT = 0.80

train = pd.read_csv(DATA / "train.csv")
targets = pd.read_csv(DATA / "target_users.csv")["user_id"].tolist()

profiles = {
    uid: dict(zip(group["item_id"], group["rating"]))
    for uid, group in train.groupby("user_id")
}

histories = {uid: set(profile) for uid, profile in profiles.items()}

assert len(targets) == len(set(targets)) == 30
assert set(targets).issubset(profiles)


def save(table, filename):
    table.to_csv(RESULTS / filename, index=False)


# Task 1: Number of co-rated items with every candidate neighbor

rows = []

for u in targets:
    for v in profiles:
        if u == v:
            continue

        x, y, overlap = common_rating_vectors(
            profiles[u], profiles[v]
        )

        eligible = overlap >= MIN_COMMON

        cosine = (
            cosine_of_vectors(x, y)
            if eligible else np.nan
        )

        agreement = (
            float(np.sum(x == y) / overlap)
            if overlap else np.nan
        )

        difference = (
            float(np.sum(np.abs(x - y)) / overlap)
            if overlap else np.nan
        )

        jaccard = jaccard_similarity(
            histories[u], histories[v]
        )

        rows.append((
            u, v, len(profiles[u]), len(profiles[v]),
            overlap, eligible, cosine, jaccard,
            agreement, difference
        ))

pairs = pd.DataFrame(rows, columns=[
    "target_user", "neighbor_user",
    "target_rating_count", "neighbor_rating_count",
    "co_rated_items", "eligible", "raw_cosine",
    "jaccard", "exact_agreement", "mean_absolute_difference"
])

assert len(pairs) == len(targets) * (len(profiles) - 1)

save(pairs, "all_candidate_pairs.csv")

overlap_summary = pairs.groupby("target_user").agg(
    candidates=("neighbor_user", "size"),
    eligible_neighbors=("eligible", "sum"),
    mean_overlap=("co_rated_items", "mean"),
    median_overlap=("co_rated_items", "median"),
    maximum_overlap=("co_rated_items", "max"),
    zero_overlap=("co_rated_items", lambda x: (x == 0).sum())
).reset_index()

save(overlap_summary, "co_rating_statistics.csv")

valid = pairs[pairs["raw_cosine"].notna()].copy()

# Keep distinct unordered pairs for selected examples.
unique = valid.assign(
    user_1=valid[["target_user", "neighbor_user"]].min(axis=1),
    user_2=valid[["target_user", "neighbor_user"]].max(axis=1)
).drop_duplicates(["user_1", "user_2"])

print("\nTask 1: Co-Rating Statistics")
print("Target users:", len(targets))
print("Candidate comparisons:", len(pairs))
print("Eligible comparisons:", len(valid))
print("Zero-overlap comparisons:", (pairs["co_rated_items"] == 0).sum())
print("Mean overlap:", round(pairs["co_rated_items"].mean(), 2))
print("TASK 1 COMPLETE")


# Task 2: Small overlap but high raw cosine similarity

low_pool = unique[
    (unique["co_rated_items"] <= LOW_MAX)
    & (unique["raw_cosine"] >= HIGH_COSINE)
]

low = low_pool.sort_values(
    ["raw_cosine", "jaccard", "target_user", "neighbor_user"],
    ascending=[False, True, True, True]
).head(5)

if len(low) < 5:
    raise ValueError("Fewer than five qualifying low-overlap pairs.")

save(low, "low_overlap_high_cosine_pairs.csv")

print("\nTask 2: Small Overlap and High Raw Cosine")
print(low[[
    "target_user", "neighbor_user", "co_rated_items", "raw_cosine"
]].round(4).to_string(index=False))
print("TASK 2 COMPLETE")


# Task 3: Larger overlap and similarity comparison

high = unique[
    unique["co_rated_items"] >= HIGH_MIN
].sort_values(
    ["co_rated_items", "target_user", "neighbor_user"],
    ascending=[False, True, True]
).head(5)

if len(high) < 5:
    raise ValueError("Fewer than five qualifying high-overlap pairs.")

save(high, "high_overlap_pairs.csv")

selected = pd.concat([
    low.assign(overlap_group="Low"),
    high.assign(overlap_group="High")
], ignore_index=True)

comparison = selected.groupby("overlap_group").agg(
    pairs=("raw_cosine", "size"),
    mean_overlap=("co_rated_items", "mean"),
    mean_cosine=("raw_cosine", "mean"),
    mean_jaccard=("jaccard", "mean")
).reset_index()

save(comparison, "overlap_group_comparison.csv")

print("\nTask 3: Larger Overlap")
print(high[[
    "target_user", "neighbor_user", "co_rated_items", "raw_cosine"
]].round(4).to_string(index=False))
print("\nComparison:")
print(comparison.round(4).to_string(index=False))
print("TASK 3 COMPLETE")


# Task 4: Jaccard similarity for the selected user pairs

jaccard_results = selected[[
    "target_user", "neighbor_user", "overlap_group",
    "target_rating_count", "neighbor_rating_count",
    "co_rated_items", "raw_cosine", "jaccard"
]].copy()

jaccard_results["union_items"] = (
    jaccard_results["target_rating_count"]
    + jaccard_results["neighbor_rating_count"]
    - jaccard_results["co_rated_items"]
)

save(jaccard_results, "selected_pairs_jaccard.csv")

print("\nTask 4: Jaccard Similarity")
print(jaccard_results.round(4).to_string(index=False))
print("TASK 4 COMPLETE")


# Task 5: Raw cosine versus number of co-rated items

plt.figure(figsize=(9, 6))

for label, mask, color in [
    ("Low overlap (3-5)", valid["co_rated_items"] <= LOW_MAX, "orange"),
    ("Medium overlap (6-29)", valid["co_rated_items"].between(6, 29), "gray"),
    ("High overlap (30+)", valid["co_rated_items"] >= HIGH_MIN, "steelblue")
]:
    group = valid[mask]

    plt.scatter(
        group["co_rated_items"], group["raw_cosine"],
        s=9, alpha=0.20, color=color, label=label
    )

plt.axhline(HIGH_COSINE, linestyle="--", color="black",
            label="High cosine threshold")

plt.xlabel("Number of Co-Rated Items")
plt.ylabel("Raw Cosine Similarity")
plt.title("Raw Cosine Similarity vs Co-Rating Overlap")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(RESULTS / "cosine_vs_overlap.png", dpi=300)
plt.close()

print("\nTASK 5 COMPLETE")


# Task 6: Whether high cosine and high Jaccard occur together

high_cos = unique[unique["raw_cosine"] >= HIGH_COSINE]

both_high = high_cos[high_cos["jaccard"] >= HIGH_JACCARD]
high_cos_low_jaccard = high_cos[high_cos["jaccard"] <= LOW_JACCARD]

association = pd.DataFrame([{
    "defined_unique_pairs": len(unique),
    "high_cosine_pairs": len(high_cos),
    "high_cosine_high_jaccard": len(both_high),
    "high_cosine_low_jaccard": len(high_cos_low_jaccard),
    "high_jaccard_given_high_cosine_percent":
        100 * len(both_high) / len(high_cos) if len(high_cos) else np.nan,
    "low_jaccard_given_high_cosine_percent":
        100 * len(high_cos_low_jaccard) / len(high_cos)
        if len(high_cos) else np.nan
}])

save(association, "cosine_jaccard_association.csv")

print("\nTask 6: Cosine and Jaccard Relationship")
print(association.round(4).to_string(index=False))
print("TASK 6 COMPLETE")


# Task 7: High agreement but low relative overlap
# Five documented counterexamples from actual training data

counterexamples = high_cos_low_jaccard[
    high_cos_low_jaccard["exact_agreement"] >= HIGH_AGREEMENT
].sort_values(
    ["jaccard", "exact_agreement", "co_rated_items",
     "target_user", "neighbor_user"],
    ascending=[True, False, False, True, True]
).head(5).copy()

if len(counterexamples) < 5:
    raise ValueError("Fewer than five qualifying counterexamples.")

counterexamples.insert(0, "case_id", range(1, 6))
save(counterexamples, "five_documented_counterexamples.csv")

evidence = []

for row in counterexamples.itertuples(index=False):
    u, v = row.target_user, row.neighbor_user

    for item in sorted(histories[u] & histories[v]):
        evidence.append({
            "case_id": row.case_id,
            "target_user": u,
            "neighbor_user": v,
            "item_id": item,
            "target_rating": profiles[u][item],
            "neighbor_rating": profiles[v][item]
        })

save(pd.DataFrame(evidence), "counterexample_rating_evidence.csv")

print("\nTask 7: High Agreement and Low Relative Overlap")
print(counterexamples[[
    "case_id", "target_user", "neighbor_user",
    "co_rated_items", "raw_cosine",
    "jaccard", "exact_agreement"
]].round(4).to_string(index=False))
print("TASK 7 COMPLETE")


# Analytical Questions: Q 1.4, Q 1.5 and Q 1.6

# Q 1.4: Perfect cosine but very low Jaccard.
q14_cosine = cosine_of_vectors([5, 1, 3], [5, 1, 3])
q14_jaccard = 3 / (100 + 100 - 3)

# Q 1.6: Adding another co-rated item can reduce cosine.
before = cosine_of_vectors([5, 1, 3], [5, 1, 3])
after = cosine_of_vectors([5, 1, 3, 1], [5, 1, 3, 5])

analysis = (
    "Q 1.4: Yes. Consider two users with 100 rated items each "
    "and only three shared items. Their common rating vectors "
    "are both (5, 1, 3).\n"
    f"Cosine = 35 / (sqrt(35) * sqrt(35)) = {q14_cosine:.4f}.\n"
    f"Jaccard = 3 / (100 + 100 - 3) = {q14_jaccard:.4f}.\n"
    "Perfect angular agreement can therefore coexist with "
    "very low overlap relative to complete rating histories.\n\n"

    "Q 1.5: No. Thirty shared ratings generally provide more "
    "evidence than three, but overlap alone does not guarantee "
    "strong agreement or accurate predictions. Neighbor "
    "selection should consider similarity, overlap reliability "
    "and validation performance together.\n\n"

    "Q 1.6: No. With three common ratings, identical vectors "
    "(5, 1, 3) give cosine "
    f"{before:.4f}. Adding ratings 1 and 5 for another shared "
    f"item increases the overlap to four but reduces cosine "
    f"to {after:.4f}. More common items do not necessarily "
    "increase similarity.\n\n"

    f"Task 6: {len(high_cos_low_jaccard)} distinct pairs have "
    "high cosine but low Jaccard. Thus high cosine does not "
    "necessarily imply high relative overlap.\n"
)

(RESULTS / "analytical_questions.txt").write_text(
    analysis, encoding="utf-8"
)

print("\nANALYTICAL QUESTIONS SAVED")


# Required Section ONE Output: Diagnostic Conclusion

density = pd.read_csv(PART1 / "density_sparsity.csv")
distribution = pd.read_csv(PART1 / "distribution_shape.csv").iloc[0]
top_items = pd.read_csv(PART1 / "top_items_summary.csv")
categories = pd.read_csv(PART1 / "user_category_summary.csv")
activity = pd.read_csv(PART1 / "activity_rating_correlation.csv").iloc[0]
history = pd.read_csv(PART1 / "similar_average_user_comparison.csv")

train_sparsity = density.loc[
    density["dataset"] == "Training Dataset", "sparsity"
].iloc[0]

top_share = top_items.loc[
    top_items["dataset"] == "full", "percentage_of_all_ratings"
].iloc[0]

diagnostic = (
    "SECTION ONE: DIAGNOSTIC CONCLUSION\n\n"

    f"The training rating matrix is {train_sparsity:.2f}% sparse, "
    "which limits co-rating evidence and may reduce prediction coverage.\n"

    f"Ratings 4 and 5 represent "
    f"{distribution['ratings_4_and_5_percentage']:.2f}% "
    "of full observations, indicating concentration toward higher ratings.\n"

    f"The most frequently rated 10% of items receive {top_share:.2f}% "
    "of all ratings, suggesting unequal item popularity.\n"

    f"User categories have different average rating habits. "
    f"The activity-rating Pearson correlation is "
    f"{activity['pearson_correlation']:.4f}. "
    "User rating bias should be considered in similarity calculations.\n"

    f"Identical user means can coexist with very different histories. "
    f"The largest Jaccard among the three Part 1 users is "
    f"{history['jaccard_similarity'].max():.4f}.\n"

    f"The target-user analysis contains {len(high_cos_low_jaccard)} "
    "distinct high-cosine, low-Jaccard pairs. The five documented "
    "counterexamples show why angular similarity alone is insufficient "
    "evidence of reliable neighbors.\n\n"

    "Subsequent experiments should examine mean-centering, "
    "overlap reliability, significance weighting, prediction "
    "accuracy and coverage using the fixed experimental split."
)

(RESULTS.parent / "diagnostic_conclusion.txt").write_text(
    diagnostic, encoding="utf-8"
)

print("\nDIAGNOSTIC CONCLUSION SAVED")
print("\nSECTION 1 - PART 2 COMPLETE")

