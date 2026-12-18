# Assigned Owner: Aziza Mostafa Hassan Hussein - 223105302
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26




# 6.2. Section TWO: Neighborhood-Based CF
# Part 1: User-Based CF: When Similarity Becomes Misleading
# Case study 2: The Discount Factor

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.common import (
    USER_METHODS, BETAS, build_user_profiles,
    discount_factor, discounted_similarity,
    rank_discounted_neighbors, predict_user_based,
    evaluate_predictions
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "processed"
CASE1 = ROOT / "results" / "section2" / "case1"
RESULTS = ROOT / "results" / "section2" / "case2"
RESULTS.mkdir(parents=True, exist_ok=True)

K = 10
THRESHOLDS = (0,) + BETAS
MISSING_PENALTY = 4.0
KEYS = ["user_id", "item_id"]

train = pd.read_csv(DATA / "train.csv")
validation = pd.read_csv(DATA / "target_validation.csv")
test = pd.read_csv(DATA / "target_test.csv")
targets = pd.read_csv(DATA / "target_users.csv")["user_id"].tolist()

profiles, means = build_user_profiles(train)

# Reuse the similarity calculations from Case study 1.
similarities = pd.read_csv(
    CASE1 / "user_similarity_scores.csv",
    float_precision="round_trip"
)

assert len(targets) == len(set(targets)) == 30
assert set(similarities["target_user"]) == set(targets)
assert len(similarities) == len(targets) * (len(profiles) - 1)


def save(table, filename):
    table.to_csv(RESULTS / filename, index=False)


# Tasks 1 and 2: Apply discounting and test thresholds

scores = similarities.copy()
overlap = similarities["co_rated_items"]

for beta in BETAS:
    scores[f"DF_{beta}"] = discount_factor(overlap, beta)

    for method in USER_METHODS:
        scores[f"{method}_DS_{beta}"] = discounted_similarity(
            similarities[method], overlap, beta
        )

save(scores, "discounted_similarity_scores.csv")

overlap_summary = pd.DataFrame([
    {
        "beta": beta,
        "eligible_pairs": int((overlap >= 3).sum()),
        "discounted_pairs": int(((overlap >= 3) & (overlap < beta)).sum())
    }
    for beta in BETAS
])

save(overlap_summary, "threshold_overlap_summary.csv")
print("\nTasks 1 and 2: Discounted Similarity")
print(overlap_summary.to_string(index=False))
print("TASKS 1 AND 2 COMPLETE")


# Task 3: Update top-10 neighbor lists

rankings = {}

for method in USER_METHODS:
    for beta in THRESHOLDS:
        ranked = rank_discounted_neighbors(
            similarities, method, K, beta
        )

        rankings[(method, beta)] = ranked

        save(ranked, f"neighbors_{method}_beta{beta}.csv")

print("\nTASK 3 COMPLETE")


# Task 4: Percentage of neighbors replaced

rows = []

for method in USER_METHODS:
    original = rankings[(method, 0)]

    for beta in BETAS:
        discounted = rankings[(method, beta)]

        for u in targets:
            before = set(original.loc[
                original["target_user"] == u, "neighbor_user"
            ])

            after = set(discounted.loc[
                discounted["target_user"] == u, "neighbor_user"
            ])

            removed = len(before - after)

            rows.append({
                "method": method, "beta": beta, "target_user": u,
                "original_neighbors": len(before),
                "retained_neighbors": len(before & after),
                "replaced_neighbors": removed,
                "replacement_percentage":
                    100 * removed / len(before) if before else np.nan
            })

replacement = pd.DataFrame(rows)
save(replacement, "neighbor_replacement_per_user.csv")

replacement_summary = replacement.groupby(
    ["method", "beta"], as_index=False
)["replacement_percentage"].mean()

save(replacement_summary, "neighbor_replacement_summary.csv")

print("\nTask 4: Average Neighbor Replacement Percentage")
print(replacement_summary.round(2).to_string(index=False))
print("TASK 4 COMPLETE")


# Task 7: Select thresholds using validation data only
# Coverage-aware validation loss is a selection criterion,
# not an alternative definition of MAE.
# Unavailable predictions incur a fixed, documented 4-point selection penalty.
# Predictions are not clipped, so 4 is a chosen penalty, not a hard error bound.

validation_rows = []
validation_predictions = []

for (method, beta), ranked in rankings.items():
    pred = predict_user_based(
        validation, ranked, profiles, means, method
    )

    metrics = evaluate_predictions(validation, pred)
    missing = metrics["requested"] - metrics["successful"]

    absolute_error = (
        metrics["MAE"] * metrics["successful"]
        if metrics["successful"] else 0.0
    )

    selection_loss = (
        absolute_error + MISSING_PENALTY * missing
    ) / metrics["requested"]

    validation_rows.append({
        "method": method, "beta": beta, "k": K,
        **metrics, "selection_loss": selection_loss
    })

    validation_predictions.append(
        pred.assign(method=method, beta=beta)
    )

validation_metrics = pd.DataFrame(validation_rows)

save(validation_metrics, "validation_metrics.csv")
save(pd.concat(validation_predictions, ignore_index=True),
     "validation_predictions.csv")

best = validation_metrics[
    validation_metrics["beta"] > 0
].sort_values(
    ["selection_loss", "Coverage", "RMSE", "beta"],
    ascending=[True, False, True, True]
).drop_duplicates("method")

save(best, "best_beta_per_method.csv")

best_overall = validation_metrics.sort_values(
    ["selection_loss", "Coverage", "RMSE", "beta", "method"],
    ascending=[True, False, True, True, True]
).head(1)

save(best_overall, "best_validation_configuration.csv")

print("\nTask 7: Best Beta Selected Using Validation Data")
print(best.round(4).to_string(index=False))
print("TASK 7 COMPLETE")


# Tasks 5 and 6: Test predictions and performance
# Test data are used only after validation selection.

test_predictions = {}
test_rows = []
prediction_tables = []

for (method, beta), ranked in rankings.items():
    pred = predict_user_based(
        test, ranked, profiles, means, method
    )

    test_predictions[(method, beta)] = pred

    test_rows.append({
        "method": method, "beta": beta, "k": K,
        **evaluate_predictions(test, pred)
    })

    output = test[KEYS + ["rating"]].merge(
        pred, on=KEYS, validate="one_to_one"
    )

    output["absolute_error"] = (
        output["rating"] - output["predicted"]
    ).abs()

    prediction_tables.append(output.assign(method=method, beta=beta))

test_metrics = pd.DataFrame(test_rows)
save(test_metrics, "test_metrics.csv")

save(pd.concat(prediction_tables, ignore_index=True),
     "test_predictions.csv")

selected_test = test_metrics.merge(
    best[["method", "beta"]], on=["method", "beta"]
)

save(selected_test, "selected_beta_test_metrics.csv")

print("\nTasks 5 and 6: Test Performance")
print(test_metrics.round(4).to_string(index=False))
print("TASKS 5 AND 6 COMPLETE")


# Fair comparison on common test observations.
# Compare baseline and every beta within each method.

common_rows = []

for method in USER_METHODS:
    common = test[KEYS + ["rating"]].copy()

    for beta in THRESHOLDS:
        column = f"beta_{beta}"

        common = common.merge(
            test_predictions[(method, beta)][KEYS + ["predicted"]]
            .rename(columns={"predicted": column}),
            on=KEYS, validate="one_to_one"
        )

    common = common.dropna()

    for beta in THRESHOLDS:
        pred = common[KEYS + [f"beta_{beta}"]].rename(
            columns={f"beta_{beta}": "predicted"}
        )

        common_rows.append({
            "method": method, "beta": beta,
            **evaluate_predictions(common, pred),
            "share_of_original_test": 100 * len(common) / len(test)
        })

common_metrics = pd.DataFrame(common_rows)
save(common_metrics, "common_support_metrics.csv")


# Task 8: Improved and worsened predictions

comparisons = []
change_summary = []

for method in USER_METHODS:
    before = test_predictions[(method, 0)].rename(columns={
        "predicted": "before", "used_neighbors": "neighbors_before"
    })

    for beta in BETAS:
        after = test_predictions[(method, beta)].rename(columns={
            "predicted": "after", "used_neighbors": "neighbors_after"
        })

        joined = test[KEYS + ["rating"]].merge(
            before, on=KEYS, validate="one_to_one"
        ).merge(after, on=KEYS, validate="one_to_one")

        both = joined["before"].notna() & joined["after"].notna()

        change_summary.append({
            "method": method, "beta": beta,
            "common_predictions": int(both.sum()),
            "gained_predictions": int((
                joined["before"].isna() & joined["after"].notna()
            ).sum()),
            "lost_predictions": int((
                joined["before"].notna() & joined["after"].isna()
            ).sum())
        })

        joined = joined.loc[both].copy()
        joined["error_before"] = abs(joined["rating"] - joined["before"])
        joined["error_after"] = abs(joined["rating"] - joined["after"])

        joined["error_change"] = (
            joined["error_after"] - joined["error_before"]
        )

        comparisons.append(joined.assign(method=method, beta=beta))

changes = pd.concat(comparisons, ignore_index=True)
save(changes, "paired_prediction_comparisons.csv")

save(pd.DataFrame(change_summary), "coverage_changes.csv")

improved = changes[changes["error_change"] < -1e-12].sort_values(
    "error_change"
).drop_duplicates(KEYS).head(2)

worsened = changes[changes["error_change"] > 1e-12].sort_values(
    "error_change", ascending=False
).drop_duplicates(KEYS).head(2)

save(improved, "improved_prediction_examples.csv")
save(worsened, "worsened_prediction_examples.csv")

print("\nTask 8: Improved Predictions")
print(improved.round(4).to_string(index=False))

print("\nWorsened Predictions")
print(worsened.round(4).to_string(index=False))

if len(improved) < 2 or len(worsened) < 2:
    print("Fewer than two qualifying examples exist in a category.")

print("TASK 8 COMPLETE")


# Task 9: Negative and undefined similarities

negative_rows = []

for method in USER_METHODS:
    original = similarities[method]

    for beta in BETAS:
        discounted = discounted_similarity(original, overlap, beta)

        negative = original < 0

        assert discounted.isna().equals(original.isna())
        assert ((discounted[negative] - original[negative]) >= -1e-12).all()

        negative_rows.append({
            "method": method, "beta": beta,
            "negative_before": int(negative.sum()),
            "negative_after": int((discounted < 0).sum()),
            "negative_magnitude_reduced": int((
                negative & (discounted.abs() < original.abs())
            ).sum()),
            "undefined_before": int(original.isna().sum()),
            "undefined_after": int(discounted.isna().sum())
        })

negative_summary = pd.DataFrame(negative_rows)
save(negative_summary, "negative_similarity_analysis.csv")

print("\nTask 9: Negative and Undefined Similarities")
print(negative_summary.to_string(index=False))
print("TASK 9 COMPLETE")


# Performance plots for the required comparisons

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, metric in zip(axes, ["MAE", "RMSE", "Coverage"]):
    for method in USER_METHODS:
        group = test_metrics[test_metrics["method"] == method]
        ax.plot(group["beta"], group[metric], marker="o", label=method)

    ax.set_title(f"Discount Factor vs {metric}")
    ax.set_xlabel("Beta (0 = no discount)")
    ax.set_ylabel(metric)
    ax.set_xticks(THRESHOLDS)
    ax.grid(alpha=0.2)
    ax.legend()

fig.tight_layout()
fig.savefig(RESULTS / "discount_factor_performance.png", dpi=300)
plt.close(fig)


# Analytical Questions: Q 2.4 - Q 2.7

analysis = (
    "Q 2.4: Yes. A negative similarity of -0.8 with DF=0.3 "
    "becomes -0.24. Its absolute magnitude decreases while its "
    "numerical value increases toward zero. Its rank among negative "
    "scores may change. In this implementation, all non-positive "
    "and undefined similarities remain excluded from prediction.\n\n"

    "Q 2.5: A larger beta penalizes more low-overlap neighbors. "
    "The updated top-k neighborhood may contain fewer users who "
    "rated the requested item, reducing coverage. However, coverage "
    "may also improve depending on the replacement neighbors.\n\n"

    "Q 2.6: Yes. Different similarity measures produce different "
    "score distributions and neighborhood rankings. Therefore, "
    "their optimal thresholds may differ.\n"
    f"{best[['method', 'beta', 'selection_loss']].to_string(index=False)}\n\n"

    "Q 2.7: Yes. Consider two neighbors A and B with original "
    "similarities 0.9 and 0.8, and overlaps of 3 and 10. "
    "For beta=10, their discounted similarities become "
    "0.9*(3/10)=0.27 and 0.8*(10/10)=0.8. "
    "B now ranks above A and has greater weight if both "
    "contribute ratings for the target item.\n\n"

    "Threshold selection uses validation data only. "
    "The criterion minimizes absolute prediction error plus a "
    "chosen penalty of 4 per unavailable prediction, divided by the "
    "number of requested predictions. This balances error and "
    "coverage and is reported separately from standard MAE.\n\n"

    f"Selected test results:\n{selected_test.round(4).to_string(index=False)}\n\n"

    "Prediction performance must be interpreted together with "
    "coverage and common-support comparisons."
)

(RESULTS / "analytical_questions.txt").write_text(
    analysis, encoding="utf-8"
)

print("\nANALYTICAL QUESTIONS SAVED")
print("\nCASE STUDY 2 COMPLETE")

