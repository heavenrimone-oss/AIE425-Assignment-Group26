# Assigned Owner: Whole Group
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26
# Team members and student IDs:
# Heaven Rimone Rezk - 223104702
# Habiba Ashraf Ahmed Ali - 223104844
# Aziza Mostafa Hassan Hussein - 223105302


# 6.2. Section TWO: Neighborhood-Based CF
# Part 2: Item-Based CF: Reliability and Prediction Stability
# Case study 2: Item-Based Significance Weighting

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.common import (
    MIN_COMMON, BETAS, build_user_profiles,
    discount_factor, discounted_similarity,
    rank_item_neighbors, predict_item_based,
    evaluate_predictions, coverage_aware_loss
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "processed"
USER_RESULTS = ROOT / "results" / "section2" / "case3"
CASE1 = ROOT / "results" / "section2" / "item_based" / "case1"
RESULTS = ROOT / "results" / "section2" / "item_based" / "case2"
RESULTS.mkdir(parents=True, exist_ok=True)

K = 10
KEYS = ["user_id", "item_id"]
THRESHOLDS = (0,) + BETAS

train = pd.read_csv(DATA / "train.csv")
validation = pd.read_csv(DATA / "target_validation.csv")
test = pd.read_csv(DATA / "target_test.csv")

profiles, means = build_user_profiles(train)
item_counts = train.groupby("item_id").size()

selected = pd.read_csv(CASE1 / "selected_target_items.csv")

with np.load(CASE1 / "item_similarity_cache.npz") as cache:
    targets = cache["targets"]
    items = cache["items"]
    overlaps = cache["overlaps"]
    scores = cache["scores"]

assert set(test["item_id"]).issubset(targets)
assert set(validation["item_id"]).issubset(targets)
assert len(selected) == 20
assert np.array_equal(targets, items)
assert overlaps.shape == (len(items), len(items))
assert scores.shape == (len(items), len(items))

def save(table, filename):
    table.to_csv(RESULTS / filename, index=False)


# Task 1: Number of common raters for each item pair

mask = targets[:, None] != items[None, :]

overlap_summary = pd.DataFrame({
    "target_item": targets,
    "candidate_items": len(items) - 1,
    "zero_overlap": ((overlaps == 0) & mask).sum(axis=1),
    "eligible_candidates": (
        (overlaps >= MIN_COMMON) & mask
    ).sum(axis=1),
    "mean_common_raters": (
        np.where(mask, overlaps, 0).sum(axis=1)
        / (len(items) - 1)
    ),
    "maximum_common_raters": np.where(
        mask, overlaps, 0
    ).max(axis=1)
})

save(overlap_summary, "common_rater_statistics.csv")

# Detailed pairwise counts remain available in the shared cache.
# Export the counts for all 20 selected diagnostic items.

pair_details = pd.read_csv(
    CASE1 / "selected_item_similarity_scores.csv"
)

save(
    pair_details[[
        "target_item", "candidate_item", "co_raters"
    ]],
    "selected_item_pair_common_raters.csv"
)

print("\nTask 1: Common Raters")
print("Total target items:", len(targets))
print("Candidate comparisons:", int(mask.sum()))
print("Eligible comparisons:",
      int(((overlaps >= MIN_COMMON) & mask).sum()))
print("TASK 1 COMPLETE")


# Task 2: Apply discounting for beta = 5, 10, 20, 40

threshold_rows = []

for beta in BETAS:
    pair_details[f"DF_{beta}"] = discount_factor(
        pair_details["co_raters"], beta
    )

    pair_details[f"DS_{beta}"] = discounted_similarity(
        pair_details["adjusted_cosine"],
        pair_details["co_raters"], beta
    )

    threshold_rows.append({
        "beta": beta,
        "defined_pairs": int(np.isfinite(scores).sum()),
        "discounted_pairs": int((
            np.isfinite(scores) & (overlaps < beta)
        ).sum())
    })

threshold_summary = pd.DataFrame(threshold_rows)

save(pair_details, "selected_discounted_item_similarities.csv")
save(threshold_summary, "discount_threshold_summary.csv")

print("\nTask 2: Discounting")
print(threshold_summary.to_string(index=False))
print("TASK 2 COMPLETE")


# Task 3: Compare top-10 similar items before and after discounting

rankings = {}

for beta in THRESHOLDS:
    ranked = rank_item_neighbors(
        targets, items, overlaps, scores, K, beta
    )

    rankings[beta] = ranked

    save(ranked, f"item_neighbors_beta{beta}.csv")


def neighbor_sets(table):
    return {
        item: set(group["neighbor_item"])
        for item, group in table.groupby("target_item")
    }


baseline = neighbor_sets(rankings[0])
replacement_rows = []

for beta in BETAS:
    current = neighbor_sets(rankings[beta])

    for item in targets:
        before = baseline.get(item, set())
        after = current.get(item, set())

        retained = len(before & after)
        replaced = len(before - after)

        replacement_rows.append({
            "target_item": item,
            "beta": beta,
            "original_neighbors": len(before),
            "retained_neighbors": retained,
            "replaced_neighbors": replaced,
            "replacement_percentage":
                100 * replaced / len(before) if before else np.nan
        })

replacement = pd.DataFrame(replacement_rows)

save(replacement, "item_neighbor_replacement.csv")

selected_replacement = replacement.merge(
    selected[["item_id", "popularity_group"]],
    left_on="target_item", right_on="item_id"
)

replacement_summary = selected_replacement.groupby(
    ["popularity_group", "beta"], as_index=False
)["replacement_percentage"].mean()

save(selected_replacement, "selected_item_neighbor_replacement.csv")
save(replacement_summary, "item_neighbor_replacement_summary.csv")

print("\nTask 3: Neighbor Replacement")
print(replacement_summary.round(4).to_string(index=False))
print("TASK 3 COMPLETE")


# Task 4: Validation selection before test evaluation

validation_rows = []

for beta, ranked in rankings.items():
    pred = predict_item_based(
        validation, ranked, profiles, means
    )

    metrics = evaluate_predictions(validation, pred)

    validation_rows.append({
        "method": "adjusted_cosine",
        "beta": beta, "k": K,
        **metrics,
        "selection_loss": coverage_aware_loss(metrics)
    })

validation_metrics = pd.DataFrame(validation_rows)
save(validation_metrics, "validation_metrics.csv")

ordered = validation_metrics.sort_values(
    ["selection_loss", "Coverage", "RMSE", "beta"],
    ascending=[True, False, True, True]
)

best = ordered.head(1)
best_discounted = ordered[ordered["beta"] > 0].head(1)

best_beta = int(best.iloc[0]["beta"])
discount_beta = int(best_discounted.iloc[0]["beta"])

save(best, "best_validation_configuration.csv")
save(best_discounted, "best_discounted_configuration.csv")

print("\nValidation Performance")
print(validation_metrics.round(4).to_string(index=False))
print("Best item-based beta:", best_beta)


# Test performance before and after discounting

predictions = {}
test_rows = []
prediction_tables = []

for beta, ranked in rankings.items():
    pred = predict_item_based(
        test, ranked, profiles, means
    )

    predictions[beta] = pred

    test_rows.append({
        "method": "adjusted_cosine",
        "beta": beta, "k": K,
        **evaluate_predictions(test, pred)
    })

    output = test[KEYS + ["rating"]].merge(
        pred, on=KEYS, validate="one_to_one"
    )

    output["absolute_error"] = abs(
        output["rating"] - output["predicted"]
    )

    prediction_tables.append(output.assign(
        method="adjusted_cosine", beta=beta, k=K
    ))

test_metrics = pd.DataFrame(test_rows)

save(test_metrics, "test_metrics.csv")
save(pd.concat(prediction_tables, ignore_index=True),
     "test_predictions.csv")

baseline_metrics = pd.read_csv(
    CASE1 / "prediction_metrics_comparison.csv"
)

old = baseline_metrics[
    baseline_metrics["approach"] == "Item-Based"
].iloc[0]

new = test_metrics[test_metrics["beta"] == 0].iloc[0]

for column in ["successful", "MAE", "RMSE", "Coverage"]:
    assert np.isclose(old[column], new[column], equal_nan=True)

print("\nTask 4: Item-Based Test Performance")
print(test_metrics.round(4).to_string(index=False))
print("Case study 1 consistency check: Passed")
print("TASK 4 COMPLETE")


# Task 5: Best user-based versus best item-based

user_best = pd.read_csv(
    USER_RESULTS / "best_validation_configuration.csv"
).iloc[0]

method = user_best["method"]
user_beta = int(user_best["beta"])
user_k = int(user_best["k"])

user_predictions = pd.read_csv(
    USER_RESULTS / "test_predictions.csv"
)

user_predictions = user_predictions[
    (user_predictions["method"] == method)
    & (user_predictions["beta"] == user_beta)
    & (user_predictions["k"] == user_k)
][KEYS + ["predicted", "used_neighbors"]].copy()

item_predictions = predictions[best_beta]

overall = pd.DataFrame([
    {
        "approach": "User-Based",
        "method": method, "beta": user_beta, "k": user_k,
        **evaluate_predictions(test, user_predictions)
    },
    {
        "approach": "Item-Based",
        "method": "adjusted_cosine", "beta": best_beta, "k": K,
        **evaluate_predictions(test, item_predictions)
    }
])

save(overall, "best_methods_overall_comparison.csv")

paired = test[KEYS + ["rating"]].merge(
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

save(paired, "best_methods_paired_predictions.csv")

common = paired.dropna(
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

save(common_metrics, "best_methods_common_support.csv")

print("\nTask 5: Overall Comparison")
print(overall.round(4).to_string(index=False))

print("\nIdentical Test Observations")
print(common_metrics.round(4).to_string(index=False))
print("TASK 5 COMPLETE")


# Task 6: Popular versus infrequently rated items
# Define popularity using training-count quartiles.
# Also analyze the original 20 diagnostic items separately.

q25 = item_counts.quantile(0.25)
q75 = item_counts.quantile(0.75)

popularity = test["item_id"].map(item_counts)

groups = {
    "Popular": popularity >= q75,
    "Infrequent": popularity <= q25,
    "Middle": (popularity > q25) & (popularity < q75),
    "Selected_Frequent_10": test["item_id"].isin(
        selected.loc[
            selected["popularity_group"] == "Frequent", "item_id"
        ]
    ),
    "Selected_Infrequent_10": test["item_id"].isin(
        selected.loc[
            selected["popularity_group"] == "Infrequent", "item_id"
        ]
    )
}

popularity_rows = []

for label, group_mask in groups.items():
    observations = test.loc[group_mask, KEYS + ["rating"]]

    before = predictions[0].rename(columns={
        "predicted": "before"
    })[KEYS + ["before"]]

    for beta in BETAS:
        after = predictions[beta].rename(columns={
            "predicted": "after"
        })[KEYS + ["after"]]

        joined = observations.merge(
            before, on=KEYS, validate="one_to_one"
        ).merge(after, on=KEYS, validate="one_to_one")

        before_metrics = evaluate_predictions(
            joined,
            joined[KEYS + ["before"]].rename(
                columns={"before": "predicted"}
            )
        )

        after_metrics = evaluate_predictions(
            joined,
            joined[KEYS + ["after"]].rename(
                columns={"after": "predicted"}
            )
        )

        both = joined.dropna(subset=["before", "after"])

        before_mae = abs(both["rating"] - both["before"]).mean()
        after_mae = abs(both["rating"] - both["after"]).mean()

        popularity_rows.append({
            "popularity_group": label,
            "beta": beta,
            "requested": len(joined),
            "common_predictions": len(both),
            "MAE_before": before_metrics["MAE"],
            "MAE_after": after_metrics["MAE"],
            "RMSE_before": before_metrics["RMSE"],
            "RMSE_after": after_metrics["RMSE"],
            "coverage_before": before_metrics["Coverage"],
            "coverage_after": after_metrics["Coverage"],
            "coverage_change":
                after_metrics["Coverage"] - before_metrics["Coverage"],
            "paired_MAE_before": before_mae,
            "paired_MAE_after": after_mae,
            "paired_MAE_improvement": before_mae - after_mae
        })

popularity_results = pd.DataFrame(popularity_rows)

save(popularity_results, "popularity_discounting_comparison.csv")

chosen_popularity = popularity_results[
    popularity_results["beta"] == discount_beta
]

save(chosen_popularity, "selected_beta_popularity_comparison.csv")

print("\nTask 6: Popularity and Discounting")
print("Infrequent threshold:", q25)
print("Popular threshold:", q75)
print(chosen_popularity.round(4).to_string(index=False))
print("TASK 6 COMPLETE")


# Performance plots

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, metric in zip(axes, ["MAE", "RMSE", "Coverage"]):
    ax.plot(
        test_metrics["beta"], test_metrics[metric],
        marker="o", color="steelblue"
    )

    ax.set_title(f"Item-Based Discounting vs {metric}")
    ax.set_xlabel("Beta (0 = no discount)")
    ax.set_ylabel("Coverage (%)" if metric == "Coverage" else metric)
    ax.set_xticks(THRESHOLDS)
    ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    RESULTS / "item_based_discounting_performance.png", dpi=300
)
plt.close(fig)

groups_to_plot = chosen_popularity[
    chosen_popularity["popularity_group"].isin(
        ["Popular", "Infrequent"]
    )
].set_index("popularity_group")

ax = groups_to_plot[
    ["coverage_before", "coverage_after"]
].plot.bar(figsize=(8, 5), rot=0)

ax.set_ylabel("Coverage (%)")
ax.set_title(f"Popularity and Coverage Before/After Beta={discount_beta}")
ax.set_ylim(0, 100)

plt.tight_layout()
plt.savefig(RESULTS / "popularity_coverage_comparison.png", dpi=300)
plt.close()


# Analytical Questions Q 2.9 - Q 2.12

analysis = (
    "Q 2.9: User-mean centering removes differences in users' "
    "rating habits. It compares whether two items are rated "
    "above or below each common user's usual rating level, "
    "rather than comparing only absolute ratings.\n\n"

    "Q 2.10: Yes. Consider three common users, each with "
    "observed ratings (3,5,1,1,1,1), giving a user mean of 2. "
    "The first item has mean rating 3 and the second has mean 5. "
    "Their centered vectors are (1,1,1) and (3,3,3). "
    "Adjusted cosine = 9/(sqrt(3)*sqrt(27)) = 1. "
    "Different item means can therefore coexist with perfect "
    "positive adjusted cosine. This is a constructed example.\n\n"

    "Q 2.11: Item relationships may be more stable when they "
    "are estimated from many users. However, a particular user "
    "may have unusual preferences or may have rated few "
    "neighboring items. Stable aggregate relationships do not "
    "guarantee accurate individual predictions. Temporal "
    "stability is not directly measured in this experiment.\n\n"

    "Q 2.12: No. Lower MAE on a smaller set of successful "
    "predictions may hide coverage limitations. Both methods "
    "must be compared on identical predicted observations, "
    "while separately reporting overall coverage.\n\n"

    f"Best item-based beta: {best_beta}\n"
    f"Best positive discount threshold: {discount_beta}\n\n"

    f"Overall results:\n{overall.round(4).to_string(index=False)}\n\n"

    f"Common-support results:\n"
    f"{common_metrics.round(4).to_string(index=False)}\n\n"

    "Popularity analysis uses training-count quartiles. "
    f"Infrequent items have at most {q25} training ratings; "
    f"popular items have at least {q75}. "
    "The original 20 diagnostic items are also reported separately. "
    "Coverage changes and paired errors must be interpreted "
    "together with group sample sizes.\n\n"

    f"{chosen_popularity.round(4).to_string(index=False)}"
)

(RESULTS / "analytical_questions.txt").write_text(
    analysis, encoding="utf-8"
)

print("\nANALYTICAL QUESTIONS SAVED")
print("\nCASE STUDY 2 COMPLETE")

