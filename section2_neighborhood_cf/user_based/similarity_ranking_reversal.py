# Assigned Owner: Aziza Mostafa Hassan Hussein - 223105302
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26




# 6.2. Section TWO: Neighborhood-Based CF
# Part 1: User-Based CF: When Similarity Becomes Misleading
# Case study 1: Similarity Ranking Reversal

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from utils.common import (
    USER_METHODS, MIN_COMMON,
    build_user_profiles, user_similarity_table,
    rank_neighbors, predict_user_based,
    evaluate_predictions, cosine_of_vectors,
    pearson_correlation
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "processed"
RESULTS = ROOT / "results" / "section2" / "case1"
RESULTS.mkdir(parents=True, exist_ok=True)

K = 10

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "target_test.csv")
targets = pd.read_csv(DATA / "target_users.csv")["user_id"].tolist()

profiles, means = build_user_profiles(train)

assert len(targets) == len(set(targets)) == 30
assert set(test["user_id"]).issubset(targets)


def save(table, filename):
    table.to_csv(RESULTS / filename, index=False)


# Tasks 1 and 2: Implement and calculate all three similarities

similarities = user_similarity_table(profiles, means, targets)
save(similarities, "user_similarity_scores.csv")

assert len(similarities) == len(targets) * (len(profiles) - 1)

print("\nTasks 1 and 2: Similarity Measures")
print("Target users:", len(targets))
print("Candidate comparisons:", len(similarities))
print(similarities[list(USER_METHODS)].describe().round(4))
print("TASKS 1 AND 2 COMPLETE")


# Task 3: Top-10 positively similar eligible neighbors

rankings = {}

for method in USER_METHODS:
    rankings[method] = rank_neighbors(similarities, method, K)

    assert (rankings[method]["similarity"] > 0).all()
    assert (rankings[method]["co_rated_items"] >= MIN_COMMON).all()

    save(rankings[method], f"top10_{method}.csv")

    print(method, "- Selected neighbors:", len(rankings[method]))

print("\nTASK 3 COMPLETE")


# Task 4: Identify substantial ranking reversals
# Substantial change: at least three replacements
# or at least three rank positions of movement.

rank_maps = {
    method: {
        uid: dict(zip(group["neighbor_user"], group["rank"]))
        for uid, group in table.groupby("target_user")
    }
    for method, table in rankings.items()
}

rows = []

for u in targets:
    for a, b in combinations(USER_METHODS, 2):
        first = rank_maps[a].get(u, {})
        second = rank_maps[b].get(u, {})
        common = first.keys() & second.keys()

        removed = len(first.keys() - second.keys())
        added = len(second.keys() - first.keys())
        movement = max(
            (abs(first[v] - second[v]) for v in common),
            default=0
        )

        rows.append({
            "target_user": u, "method_1": a, "method_2": b,
            "common_neighbors": len(common),
            "removed_neighbors": removed,
            "added_neighbors": added,
            "maximum_rank_movement": movement
        })

changes = pd.DataFrame(rows)
save(changes, "all_ranking_changes.csv")

cases = changes[
    (changes["removed_neighbors"] >= 3)
    | (changes["added_neighbors"] >= 3)
    | (changes["maximum_rank_movement"] >= 3)
].sort_values(
    ["removed_neighbors", "maximum_rank_movement", "target_user"],
    ascending=[False, False, True]
).drop_duplicates("target_user").head(5).copy()

if len(cases) < 5:
    raise ValueError("Fewer than five distinct ranking reversal cases.")

cases.insert(0, "case_id", range(1, 6))
save(cases, "five_ranking_reversal_cases.csv")

print("\nTask 4: Similarity Ranking Reversal")
print(cases.to_string(index=False))
print("TASK 4 COMPLETE")


# Task 5: Detailed evidence for two ranking reversal cases

ranking_evidence = []
rating_evidence = []

for case in cases.head(2).itertuples(index=False):
    u = case.target_user

    selected = set().union(
        *(rank_maps[method].get(u, {}) for method in USER_METHODS)
    )

    for v in sorted(selected):
        pair = similarities[
            (similarities["target_user"] == u)
            & (similarities["neighbor_user"] == v)
        ].iloc[0]

        common = sorted(profiles[u].keys() & profiles[v].keys())
        mean_u_common = sum(profiles[u][i] for i in common) / len(common)
        mean_v_common = sum(profiles[v][i] for i in common) / len(common)

        ranking_evidence.append({
            "case_id": case.case_id,
            "target_user": u, "neighbor_user": v,
            "co_rated_items": len(common),
            "target_full_mean": means[u],
            "neighbor_full_mean": means[v],
            "target_common_mean": mean_u_common,
            "neighbor_common_mean": mean_v_common,
            **{method: pair[method] for method in USER_METHODS},
            **{
                f"{method}_rank": rank_maps[method].get(u, {}).get(v, np.nan)
                for method in USER_METHODS
            }
        })

        for i in common:
            ru, rv = profiles[u][i], profiles[v][i]

            rating_evidence.append({
                "case_id": case.case_id,
                "target_user": u, "neighbor_user": v,
                "item_id": i,
                "target_rating": ru, "neighbor_rating": rv,
                "target_mcs_centered": ru - means[u],
                "neighbor_mcs_centered": rv - means[v],
                "target_pcc_centered": ru - mean_u_common,
                "neighbor_pcc_centered": rv - mean_v_common
            })

save(pd.DataFrame(ranking_evidence), "detailed_neighbor_rankings.csv")
save(pd.DataFrame(rating_evidence), "detailed_centering_calculations.csv")

print("\nTask 5: Detailed ranking and centering evidence saved.")
print("TASK 5 COMPLETE")


# Task 6: Generate predictions using corresponding equations

predictions = {}

for method in USER_METHODS:
    result = predict_user_based(
        test, rankings[method], profiles, means, method
    )

    predictions[method] = result

    output = test[["user_id", "item_id", "rating"]].merge(
        result, on=["user_id", "item_id"], validate="one_to_one"
    )

    output["absolute_error"] = (
        output["rating"] - output["predicted"]
    ).abs()

    save(output, f"predictions_{method}.csv")

print("\nTask 6: Predictions generated")
print("Requested test ratings per method:", len(test))
print("TASK 6 COMPLETE")


# Task 7: MAE, RMSE and prediction coverage

metrics = pd.DataFrame([
    {
        "method": method, "k": K,
        **evaluate_predictions(test, predictions[method])
    }
    for method in USER_METHODS
])

save(metrics, "prediction_metrics.csv")

print("\nTask 7: Prediction Performance")
print(metrics.round(4).to_string(index=False))


# Fair comparison on observations predicted by all methods.

common_support = test[["user_id", "item_id", "rating"]].copy()

for method in USER_METHODS:
    result = predictions[method][
        ["user_id", "item_id", "predicted"]
    ].rename(columns={"predicted": method})

    common_support = common_support.merge(
        result, on=["user_id", "item_id"], validate="one_to_one"
    )

common_support = common_support.dropna(subset=list(USER_METHODS))

common_metrics = pd.DataFrame([
    {
        "method": method,
        **evaluate_predictions(
            common_support,
            common_support[["user_id", "item_id", method]].rename(
                columns={method: "predicted"}
            )
        )
    }
    for method in USER_METHODS
])

save(common_metrics, "common_support_metrics.csv")

print("\nCommon-support comparison:")
print(common_metrics.round(4).to_string(index=False))
print("TASK 7 COMPLETE")


# Analytical Questions: Q 2.1, Q 2.2 and Q 2.3

# Q 2.1: High raw cosine but strongly negative Pearson.

opposite = similarities[
    (similarities["raw_cosine"] >= 0.95)
    & (similarities["pcc"] <= -0.8)
].sort_values(["pcc", "target_user", "neighbor_user"]).head(1)

if len(opposite):
    pair = opposite.iloc[0]
    u, v = int(pair["target_user"]), int(pair["neighbor_user"])

    common = sorted(profiles[u].keys() & profiles[v].keys())

    q21 = (
        f"Actual pair: users {u} and {v}, "
        f"{len(common)} common items, "
        f"raw cosine={pair['raw_cosine']:.4f}, "
        f"Pearson={pair['pcc']:.4f}."
    )

    save(pd.DataFrame({
        "item_id": common,
        "target_rating": [profiles[u][i] for i in common],
        "neighbor_rating": [profiles[v][i] for i in common]
    }), "q21_counterexample_ratings.csv")

else:
    x, y = [4, 5, 4], [5, 4, 5]

    q21 = (
        f"Constructed example: {x} and {y}; "
        f"raw cosine={cosine_of_vectors(x, y):.4f}, "
        f"Pearson={pearson_correlation(x, y):.4f}."
    )

# Q 2.2: Find where mean-centering worsens prediction.

comparison = common_support.copy()

comparison["raw_error"] = abs(
    comparison["rating"] - comparison["raw_cosine"]
)

comparison["mcs_error"] = abs(
    comparison["rating"] - comparison["mcs"]
)

worse = comparison[
    comparison["mcs_error"] > comparison["raw_error"] + 1e-12
].copy()

worse["error_increase"] = worse["mcs_error"] - worse["raw_error"]
worse = worse.sort_values("error_increase", ascending=False).head(1)

if len(worse):
    save(worse, "q22_mean_centering_counterexample.csv")
    q22 = worse.to_string(index=False)
else:
    q22 = (
        "Constructed example: target ratings (1,2,3), mean=2; "
        "neighbor ratings (1,2,3,5), mean=2.75. "
        "For an actual rating of 5, raw prediction=5, "
        "while centered prediction=2+(5-2.75)=4.25."
    )

# Q 2.3: Different rankings with an unchanged prediction.

same = common_support[
    common_support["user_id"].isin(cases["target_user"])
    & np.isclose(
        common_support["raw_cosine"], common_support["mcs"],
        rtol=0, atol=1e-10
    )
].copy()

# Require a raw-cosine/MCS ranking difference.
same = same[same["user_id"].map(
    lambda u: rank_maps["raw_cosine"].get(u, {})
    != rank_maps["mcs"].get(u, {})
)].head(1)

if len(same):
    save(same, "q23_unchanged_prediction.csv")
    q23 = same.to_string(index=False)
else:
    q23 = (
        "Consider neighbors rating the target item as 4, "
        "with their full means and the target mean also equal to 4. "
        "Their order can change while raw and centered "
        "predictions remain 4."
    )

analysis = (
    f"Q 2.1: Yes. {q21}\n"
    "Raw cosine measures angular alignment of positive ratings. "
    "Pearson measures centered deviations, which may be opposite.\n\n"

    f"Q 2.2: No. {q22}\n"
    "Mean-centering can remove useful rating-level information, "
    "and user means may be unreliable with sparse histories.\n\n"

    f"Q 2.3: Yes. {q23}\n"
    "Changing ranks need not change the weighted aggregate. "
    "This occurs when contributing ratings or deviations are "
    "identical, or changes in contributions cancel out.\n\n"

    "Performance comparison:\n"
    f"{metrics.round(4).to_string(index=False)}\n\n"
    "Methods with different coverage must not be ranked "
    "solely by MAE or RMSE. Compare common-support errors "
    "and overall coverage together."
)

(RESULTS / "analytical_questions.txt").write_text(
    analysis, encoding="utf-8"
)

print("\nANALYTICAL QUESTIONS SAVED")
print("\nCASE STUDY 1 COMPLETE")

