# Assigned Owner: Whole Group
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26
# Team members and student IDs:
# Heaven Rimone Rezk - 223104702
# Habiba Ashraf Ahmed Ali - 223104844
# Aziza Mostafa Hassan Hussein - 223105302



# 6.2. Section TWO: Neighborhood-Based CF
# Section TWO Deliverables

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from utils.common import (
    build_user_profiles,
    rank_discounted_neighbors,
    rank_item_neighbors,
    predict_user_based,
    predict_item_based,
    evaluate_predictions
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "processed"
SECTION2 = ROOT / "results" / "section2"

CASE1 = SECTION2 / "case1"
CASE2 = SECTION2 / "case2"
CASE3 = SECTION2 / "case3"

ITEM1 = SECTION2 / "item_based" / "case1"
ITEM2 = SECTION2 / "item_based" / "case2"

RESULTS = SECTION2 / "consolidated"
RESULTS.mkdir(parents=True, exist_ok=True)

KEYS = ["user_id", "item_id"]
CONFIG = ["approach", "method", "beta", "k"]

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "target_test.csv")

profiles, means = build_user_profiles(train)

similarities = pd.read_csv(
    CASE1 / "user_similarity_scores.csv",
    float_precision="round_trip"
)

with np.load(ITEM1 / "item_similarity_cache.npz") as cache:
    targets = cache["targets"]
    items = cache["items"]
    overlaps = cache["overlaps"]
    scores = cache["scores"]


def save(table, filename):
    table.to_csv(RESULTS / filename, index=False)


# Consolidated comparison of all tested configurations

sources = [
    (CASE2, "User-Based"),
    (CASE3, "User-Based"),
    (ITEM2, "Item-Based")
]

validation = pd.concat([
    pd.read_csv(folder / "validation_metrics.csv")
    .assign(approach=approach)
    for folder, approach in sources
], ignore_index=True).drop_duplicates(CONFIG)


stored_predictions = pd.concat([
    pd.read_csv(CASE2 / "test_predictions.csv")
    .assign(approach="User-Based", k=10),

    pd.read_csv(CASE3 / "test_predictions.csv")
    .assign(approach="User-Based"),

    pd.read_csv(ITEM2 / "test_predictions.csv")
    .assign(approach="Item-Based")

], ignore_index=True).drop_duplicates(CONFIG + KEYS)

stored_groups = {
    config: group
    for config, group in stored_predictions.groupby(CONFIG)
}

assert len(validation) == 29

save(validation, "all_validation_configurations.csv")


# Neighbor stability

def neighbor_retention(before, after, target_col, neighbor_col):
    old = {
        target: set(group[neighbor_col])
        for target, group in before.groupby(target_col)
    }

    new = {
        target: set(group[neighbor_col])
        for target, group in after.groupby(target_col)
    }

    rates = [
        100 * len(neighbors & new.get(target, set())) / len(neighbors)
        for target, neighbors in old.items()
        if neighbors
    ]

    return float(np.mean(rates)) if rates else np.nan


# Prediction accuracy, coverage, neighbor stability,
# computational cost and strongest observed failure cases

rows = []
failures = []
missing_examples = []

common = test[KEYS + ["rating"]].copy()
configurations = []

item_mask = targets[:, None] != items[None, :]

for index, config in enumerate(
    validation[CONFIG].itertuples(index=False, name=None)
):

    approach, method, beta, k = config
    beta, k = int(beta), int(k)

    if approach == "User-Based":

        baseline = rank_discounted_neighbors(
            similarities, method, k, 0
        )

        start = perf_counter()

        ranked = rank_discounted_neighbors(
            similarities, method, k, beta
        )

        ranking_seconds = perf_counter() - start

        retention = neighbor_retention(
            baseline, ranked,
            "target_user", "neighbor_user"
        )

        candidate_pairs = len(similarities)

        defined_pairs = int(
            similarities[method].notna().sum()
        )

        overlap_work = int(
            similarities["co_rated_items"].sum()
        )

        mean_overlap = ranked["co_rated_items"].mean()

        def predict():
            return predict_user_based(
                test, ranked, profiles, means, method
            )

    else:

        baseline = rank_item_neighbors(
            targets, items, overlaps, scores, k, 0
        )

        start = perf_counter()

        ranked = rank_item_neighbors(
            targets, items, overlaps, scores, k, beta
        )

        ranking_seconds = perf_counter() - start

        retention = neighbor_retention(
            baseline, ranked,
            "target_item", "neighbor_item"
        )

        candidate_pairs = int(item_mask.sum())
        defined_pairs = int(np.isfinite(scores).sum())
        overlap_work = int(overlaps[item_mask].sum())

        mean_overlap = ranked["co_raters"].mean()

        def predict():
            return predict_item_based(
                test, ranked, profiles, means
            )

    # Computational cost:
    # Median prediction execution time over three runs.

    times = []

    for repeat in range(3):
        start = perf_counter()
        pred = predict()
        times.append(perf_counter() - start)

    metrics = evaluate_predictions(test, pred)

    # Verify consistency with previous experiments.

    previous = stored_groups[
        (approach, method, beta, k)
    ]

    check = previous[KEYS + ["predicted"]].merge(
        pred[KEYS + ["predicted"]],
        on=KEYS,
        suffixes=("_old", "_new"),
        validate="one_to_one"
    )

    assert len(check) == len(test)

    assert np.allclose(
        check["predicted_old"],
        check["predicted_new"],
        equal_nan=True
    ), f"Prediction inconsistency: {config}"

    joined = test[KEYS + ["rating"]].merge(
        pred, on=KEYS, validate="one_to_one"
    )

    joined["absolute_error"] = abs(
        joined["rating"] - joined["predicted"]
    )

    metadata = {
        "approach": approach,
        "method": method,
        "beta": beta,
        "k": k
    }

    rows.append({
        **metadata,
        **metrics,
        "neighbor_retention_percent": retention,
        "neighbor_replacement_percent": 100 - retention,
        "mean_selected_overlap": mean_overlap,
        "candidate_pairs": candidate_pairs,
        "defined_similarity_pairs": defined_pairs,
        "total_pair_overlap_evidence": overlap_work,
        "stored_neighbor_entries": len(ranked),
        "online_neighbor_checks_upper_bound": len(test) * k,
        "mean_contributing_neighbors":
            pred["used_neighbors"].mean(),
        "ranking_seconds": ranking_seconds,
        "median_prediction_seconds":
            float(np.median(times))
    })

    # Strongest observed prediction failures.

    failures.append(
        joined.dropna(subset=["predicted"])
        .nlargest(3, "absolute_error")
        .assign(**metadata)
    )

    # Missing prediction examples.

    missing_examples.append(
        joined[joined["predicted"].isna()]
        .head(1)
        .assign(**metadata)
    )

    # Store predictions for common-support comparison.

    column = f"prediction_{index}"
    configurations.append((column, metadata))

    common = common.merge(
        pred[KEYS + ["predicted"]].rename(
            columns={"predicted": column}
        ),
        on=KEYS,
        validate="one_to_one"
    )

    print(
        f"Verified: {approach}, {method}, "
        f"beta={beta}, k={k}"
    )


# Consolidated comparison table

comparison = pd.DataFrame(rows)

comparison = comparison.merge(
    validation[CONFIG + ["selection_loss"]],
    on=CONFIG,
    validate="one_to_one"
)

save(comparison, "consolidated_comparison.csv")


# Strongest observed failure cases

failure_table = pd.concat(
    failures, ignore_index=True
).sort_values(
    "absolute_error", ascending=False
)

save(
    failure_table,
    "strongest_observed_failure_cases.csv"
)

save(
    pd.concat(missing_examples, ignore_index=True),
    "missing_prediction_examples.csv"
)


# Common-support comparison

common = common.dropna()
common_rows = []

for column, metadata in configurations:

    pred = common[KEYS + [column]].rename(
        columns={column: "predicted"}
    )

    common_rows.append({
        **metadata,
        **evaluate_predictions(common, pred),
        "share_of_original_test":
            100 * len(common) / len(test)
    })

save(
    pd.DataFrame(common_rows),
    "all_configurations_common_support.csv"
)


# Computational cost comparison

cost_columns = CONFIG + [
    "candidate_pairs",
    "defined_similarity_pairs",
    "total_pair_overlap_evidence",
    "stored_neighbor_entries",
    "online_neighbor_checks_upper_bound",
    "mean_contributing_neighbors",
    "ranking_seconds",
    "median_prediction_seconds"
]

save(
    comparison[cost_columns],
    "computational_cost_comparison.csv"
)


# Recommend a similarity measure, beta and k.
# Selection is based only on validation data.

ordered = validation.sort_values(
    ["selection_loss", "Coverage", "RMSE", "k", "beta", "method"],
    ascending=[True, False, True, True, True, True]
)

best_by_approach = ordered.drop_duplicates("approach")
best_overall = ordered.head(1)

save(
    best_by_approach,
    "best_configuration_per_approach.csv"
)

save(
    best_overall,
    "recommended_configuration.csv"
)

final = comparison.merge(
    best_overall[CONFIG],
    on=CONFIG,
    validate="one_to_one"
)

save(
    final,
    "recommended_configuration_test_results.csv"
)

chosen = best_overall.iloc[0]
result = final.iloc[0]


# Evidence-based final engineering recommendation

recommendation = (
    "SECTION TWO: FINAL ENGINEERING RECOMMENDATION\n\n"

    "The recommended configuration was selected using "
    "validation data only and the documented coverage-aware "
    "selection criterion.\n\n"

    f"Approach: {chosen['approach']}\n"
    f"Similarity measure: {chosen['method']}\n"
    f"Discount threshold: {int(chosen['beta'])}\n"
    f"Neighborhood size: {int(chosen['k'])}\n\n"

    f"Validation MAE: {chosen['MAE']:.4f}\n"
    f"Validation RMSE: {chosen['RMSE']:.4f}\n"
    f"Validation coverage: {chosen['Coverage']:.2f}%\n"
    f"Validation selection loss: "
    f"{chosen['selection_loss']:.4f}\n\n"

    f"Test MAE: {result['MAE']:.4f}\n"
    f"Test RMSE: {result['RMSE']:.4f}\n"
    f"Test coverage: {result['Coverage']:.2f}%\n"
    f"Successful predictions: {int(result['successful'])}\n"

    f"Neighbor retention after discounting: "
    f"{result['neighbor_retention_percent']:.2f}%\n"

    f"Median prediction time: "
    f"{result['median_prediction_seconds']:.6f} seconds\n\n"

    "The recommendation balances prediction accuracy "
    "and coverage among the tested configurations. "
    "User-based CF was evaluated with neighborhood sizes "
    "5, 10, 20 and 40, whereas item-based CF used k=10. "
    "The results do not establish universal superiority "
    "of either approach.\n\n"

    "Neighbor stability is measured by retention of the "
    "original top-k neighborhood after discounting at "
    "the same neighborhood size. This does not measure "
    "temporal stability.\n\n"

    "Computational cost is evaluated using candidate-pair "
    "counts, overlap evidence, neighborhood storage, "
    "online neighbor checks, ranking time and median "
    "prediction time.\n\n"
    "With m users, n items and t target users, "
    "the dense worst-case similarity computation "
    "is O(t*m*n) for user-based CF and O(n*n*m) "
    "for full item-based CF. Sparse processing reduces "
    "actual observed work. Prediction with prepared "
    "neighborhoods requires O(k) work per request.\n\n"

    "Offline similarity generation time is not measured "
    "in this benchmark. File loading is also excluded "
    "from the prediction timing. Prediction timing includes "
    "the preparation of neighborhood lookup structures.\n\n"

    "Failure cases include large absolute prediction "
    "errors and missing predictions caused by insufficient "
    "usable neighborhood evidence. See the consolidated "
    "failure tables and previous case-study evidence.\n\n"

    f"Common-support observations across all configurations: "
    f"{len(common)} out of {len(test)}.\n"

    "Accuracy comparisons on common support must be "
    "interpreted together with overall prediction coverage."
)

(RESULTS / "final_recommendation.txt").write_text(
    recommendation, encoding="utf-8"
)


# Final results

print("\nConsolidated configurations:", len(comparison))
print("Common test observations:", len(common))

print("\nBest configuration per approach:")
print(best_by_approach.round(4).to_string(index=False))

print("\nFinal recommended configuration:")
print(best_overall.round(4).to_string(index=False))

print("\nSelected configuration test performance:")
print(final.round(4).to_string(index=False))

print("\nPrediction consistency checks: Passed")
print("\nSECTION TWO DELIVERABLES COMPLETE")

