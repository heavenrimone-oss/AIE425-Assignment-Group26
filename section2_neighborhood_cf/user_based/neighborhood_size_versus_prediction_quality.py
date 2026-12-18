# Assigned Owner: Aziza Mostafa Hassan Hussein - 223105302
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26




# 6.2. Section TWO: Neighborhood-Based CF
# Part 1: User-Based CF: When Similarity Becomes Misleading
# Case study 3: Neighborhood Size Versus Prediction Quality

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.common import (
    USER_METHODS, build_user_profiles,
    rank_discounted_neighbors, predict_user_based,
    evaluate_predictions, coverage_aware_loss
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "processed"
CASE1 = ROOT / "results" / "section2" / "case1"
CASE2 = ROOT / "results" / "section2" / "case2"
RESULTS = ROOT / "results" / "section2" / "case3"
RESULTS.mkdir(parents=True, exist_ok=True)

K_VALUES = (5, 10, 20, 40)
KEYS = ["user_id", "item_id"]

train = pd.read_csv(DATA / "train.csv")
validation = pd.read_csv(DATA / "target_validation.csv")
targets = pd.read_csv(DATA / "target_users.csv")["user_id"].tolist()

similarities = pd.read_csv(
    CASE1 / "user_similarity_scores.csv",
    float_precision="round_trip"
)

best_beta = pd.read_csv(CASE2 / "best_beta_per_method.csv")
betas = dict(zip(best_beta["method"], best_beta["beta"]))

profiles, means = build_user_profiles(train)

assert len(targets) == len(set(targets)) == 30
assert set(betas) == set(USER_METHODS)
assert set(similarities["target_user"]) == set(targets)


def save(table, filename):
    table.to_csv(RESULTS / filename, index=False)


# Task 1: Repeat best-performing user-based configurations
# for k = 5, 10, 20, 40

rankings = {}

for method in USER_METHODS:
    beta = int(betas[method])

    # Rank once and reuse nested neighborhoods.
    largest = rank_discounted_neighbors(
        similarities, method, max(K_VALUES), beta
    )

    for k in K_VALUES:
        ranked = largest[largest["rank"] <= k].copy()
        rankings[(method, k)] = ranked

        save(ranked, f"neighbors_{method}_k{k}.csv")

print("\nTask 1: Neighborhood Configurations")
print("Target users:", len(targets))
print("Best beta per method:", betas)
print("Neighborhood sizes:", K_VALUES)
print("Total configurations:", len(rankings))
print("TASK 1 COMPLETE")


# Validation evaluation for Task 5
# Select configurations without using test ratings.

validation_rows = []

for (method, k), ranked in rankings.items():
    pred = predict_user_based(
        validation, ranked, profiles, means, method
    )

    metrics = evaluate_predictions(validation, pred)

    validation_rows.append({
        "method": method,
        "beta": int(betas[method]),
        "k": k,
        **metrics,
        "selection_loss": coverage_aware_loss(metrics)
    })

validation_metrics = pd.DataFrame(validation_rows)
save(validation_metrics, "validation_metrics.csv")

ordered = validation_metrics.sort_values(
    ["selection_loss", "Coverage", "RMSE", "k", "method"],
    ascending=[True, False, True, True, True]
)

best_per_method = ordered.drop_duplicates("method")
best_overall = ordered.head(1)

save(best_per_method, "best_k_per_method.csv")
save(best_overall, "best_validation_configuration.csv")

print("\nValidation Performance")
print(validation_metrics.round(4).to_string(index=False))


# Task 2: Compare MAE, RMSE and prediction coverage

test = pd.read_csv(DATA / "target_test.csv")

predictions = {}
test_rows = []
prediction_tables = []

for (method, k), ranked in rankings.items():
    pred = predict_user_based(
        test, ranked, profiles, means, method
    )

    predictions[(method, k)] = pred

    test_rows.append({
        "method": method,
        "beta": int(betas[method]),
        "k": k,
        **evaluate_predictions(test, pred)
    })

    output = test[KEYS + ["rating"]].merge(
        pred, on=KEYS, validate="one_to_one"
    )

    output["absolute_error"] = (
        output["rating"] - output["predicted"]
    ).abs()

    prediction_tables.append(
        output.assign(method=method, beta=int(betas[method]), k=k)
    )

test_metrics = pd.DataFrame(test_rows)

save(test_metrics, "test_metrics.csv")
save(pd.concat(prediction_tables, ignore_index=True),
     "test_predictions.csv")

# Verify k=10 results against Case study 2.

previous = pd.read_csv(CASE2 / "selected_beta_test_metrics.csv")

check = test_metrics[test_metrics["k"] == 10].merge(
    previous, on=["method", "beta", "k"],
    suffixes=("_new", "_old"), validate="one_to_one"
)

assert len(check) == len(USER_METHODS)

for column in ["requested", "successful", "MAE", "RMSE", "Coverage"]:
    assert np.allclose(
        check[f"{column}_new"],
        check[f"{column}_old"],
        equal_nan=True
    ), f"Inconsistent k=10 results: {column}"

print("\nTask 2: Test Performance")
print(test_metrics.round(4).to_string(index=False))
print("Case study 2 consistency check: Passed")
print("TASK 2 COMPLETE")


# Common-support comparison for fair accuracy evaluation

common_rows = []
all_common = test[KEYS + ["rating"]].copy()

for method in USER_METHODS:
    common = test[KEYS + ["rating"]].copy()

    for k in K_VALUES:
        name = f"{method}_k{k}"

        pred = predictions[(method, k)][KEYS + ["predicted"]].rename(
            columns={"predicted": name}
        )

        common = common.merge(pred, on=KEYS, validate="one_to_one")
        all_common = all_common.merge(pred, on=KEYS, validate="one_to_one")

    common = common.dropna()

    for k in K_VALUES:
        pred = common[KEYS + [f"{method}_k{k}"]].rename(
            columns={f"{method}_k{k}": "predicted"}
        )

        common_rows.append({
            "method": method, "k": k,
            **evaluate_predictions(common, pred),
            "share_of_original_test": 100 * len(common) / len(test)
        })

save(pd.DataFrame(common_rows), "common_support_metrics.csv")

# Compare all methods and k values on one identical test subset.

all_common = all_common.dropna()
all_rows = []

for method in USER_METHODS:
    for k in K_VALUES:
        pred = all_common[KEYS + [f"{method}_k{k}"]].rename(
            columns={f"{method}_k{k}": "predicted"}
        )

        all_rows.append({
            "method": method, "k": k,
            **evaluate_predictions(all_common, pred),
            "share_of_original_test": 100 * len(all_common) / len(test)
        })

save(pd.DataFrame(all_rows), "all_methods_common_support.csv")


# Tasks 3 and 4: Worsened accuracy and rating evidence

user_changes = []
evidence_rows = []
evidence_examples = []

for method in USER_METHODS:
    for small_k, large_k in zip(K_VALUES[:-1], K_VALUES[1:]):

        before = predictions[(method, small_k)].rename(columns={
            "predicted": "before",
            "used_neighbors": "neighbors_before"
        })

        after = predictions[(method, large_k)].rename(columns={
            "predicted": "after",
            "used_neighbors": "neighbors_after"
        })

        joined = test[KEYS + ["rating"]].merge(
            before, on=KEYS, validate="one_to_one"
        ).merge(after, on=KEYS, validate="one_to_one")

        # Task 4: Actual neighbors who rated the target item.

        joined["extra_rating_evidence"] = (
            joined["neighbors_after"] - joined["neighbors_before"]
        )

        # Nested neighborhoods cannot lose rating evidence.
        assert (joined["extra_rating_evidence"] >= 0).all()

        evidence_rows.append({
            "method": method,
            "k_before": small_k,
            "k_after": large_k,
            "requested": len(joined),
            "mean_evidence_before": joined["neighbors_before"].mean(),
            "mean_evidence_after": joined["neighbors_after"].mean(),
            "increased_evidence": int(
                (joined["extra_rating_evidence"] > 0).sum()
            ),
            "unchanged_evidence": int(
                (joined["extra_rating_evidence"] == 0).sum()
            ),
            "zero_evidence_after": int(
                (joined["neighbors_after"] == 0).sum()
            )
        })

        unchanged = joined[
            joined["extra_rating_evidence"] == 0
        ].sort_values(
            ["neighbors_before", "user_id", "item_id"],
            ascending=[False, True, True]
        ).head(5)

        evidence_examples.append(unchanged.assign(
            method=method, k_before=small_k, k_after=large_k
        ))

        # Task 3: Compare each user's errors on identical ratings.

        both = joined.dropna(subset=["before", "after"]).copy()

        both["error_before"] = abs(both["rating"] - both["before"])
        both["error_after"] = abs(both["rating"] - both["after"])

        summary = both.groupby("user_id").agg(
            common_predictions=("rating", "size"),
            MAE_before=("error_before", "mean"),
            MAE_after=("error_after", "mean")
        ).reset_index()

        summary["MAE_change"] = summary["MAE_after"] - summary["MAE_before"]

        user_changes.append(summary.assign(
            method=method, k_before=small_k, k_after=large_k
        ))

changes = pd.concat(user_changes, ignore_index=True)

worsened = changes[
    changes["MAE_change"] > 1e-12
].sort_values("MAE_change", ascending=False)

examples = worsened.drop_duplicates("user_id").head(5)

save(changes, "per_user_accuracy_changes.csv")
save(worsened, "users_with_worsened_accuracy.csv")
save(examples, "worsened_accuracy_examples.csv")

print("\nTask 3: Users with Worsened Prediction Accuracy")
print("Distinct affected users:", worsened["user_id"].nunique())
print(examples.round(4).to_string(index=False))
print("TASK 3 COMPLETE")

evidence = pd.DataFrame(evidence_rows)

save(evidence, "rating_evidence_summary.csv")
save(pd.concat(evidence_examples, ignore_index=True),
     "unchanged_rating_evidence_examples.csv")

print("\nTask 4: Neighborhood Size and Rating Evidence")
print(evidence.round(4).to_string(index=False))
print("TASK 4 COMPLETE")


# Task 5: Recommend neighborhood size based on observed trade-offs

selected_test = test_metrics.merge(
    best_per_method[["method", "beta", "k"]],
    on=["method", "beta", "k"]
)

final_test = test_metrics.merge(
    best_overall[["method", "beta", "k"]],
    on=["method", "beta", "k"]
)

save(selected_test, "selected_configurations_test_metrics.csv")
save(final_test, "best_configuration_test_metrics.csv")

chosen = best_overall.iloc[0]
final = final_test.iloc[0]

recommendation = (
    "NEIGHBORHOOD SIZE RECOMMENDATION\n\n"

    "Configurations were selected using validation data only. "
    "The selection criterion balances absolute prediction error "
    "and coverage using a penalty of 4 per unavailable prediction.\n\n"

    f"Recommended method: {chosen['method']}\n"
    f"Recommended beta: {int(chosen['beta'])}\n"
    f"Recommended k: {int(chosen['k'])}\n"
    f"Validation MAE: {chosen['MAE']:.4f}\n"
    f"Validation RMSE: {chosen['RMSE']:.4f}\n"
    f"Validation coverage: {chosen['Coverage']:.2f}%\n"
    f"Validation selection loss: {chosen['selection_loss']:.4f}\n\n"

    f"Test MAE: {final['MAE']:.4f}\n"
    f"Test RMSE: {final['RMSE']:.4f}\n"
    f"Test coverage: {final['Coverage']:.2f}%\n\n"

    f"Increasing k worsened accuracy for "
    f"{worsened['user_id'].nunique()} distinct target users "
    "in at least one tested transition, on paired observations.\n"

    f"Across the tested transitions, "
    f"{evidence['unchanged_evidence'].sum()} configuration-observation "
    "comparisons showed unchanged rating evidence.\n\n"

    "A larger neighborhood may improve coverage but can introduce "
    "less similar neighbors. Accuracy, coverage and computational "
    "cost should therefore be considered together. The recommended "
    "configuration is the best among the tested validation settings, "
    "not a universally optimal neighborhood size."
)

(RESULTS / "neighborhood_recommendation.txt").write_text(
    recommendation, encoding="utf-8"
)

print("\nTask 5: Best Neighborhood Size per Method")
print(best_per_method.round(4).to_string(index=False))

print("\nRecommended Configuration")
print(best_overall.round(4).to_string(index=False))

print("\nSelected Configuration Test Performance")
print(final_test.round(4).to_string(index=False))
print("TASK 5 COMPLETE")


# Performance plots

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, metric in zip(axes, ["MAE", "RMSE", "Coverage"]):
    for method in USER_METHODS:
        group = test_metrics[test_metrics["method"] == method]

        ax.plot(group["k"], group[metric],
                marker="o", label=method)

    ax.set_title(f"Neighborhood Size vs {metric}")
    ax.set_xlabel("Neighborhood Size (k)")
    ax.set_ylabel("Coverage (%)" if metric == "Coverage" else metric)
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=0.2)
    ax.legend()

fig.tight_layout()
fig.savefig(RESULTS / "neighborhood_size_performance.png", dpi=300)
plt.close(fig)


# Analytical Question Q 2.8

analysis = (
    "Q 2.8: Yes. Consider a neighbor with similarity -0.8 "
    "and three co-rated items. For beta=10, DF=0.3, "
    "so DS=-0.8*0.3=-0.24.\n\n"

    "The absolute similarity decreases from 0.8 to 0.24, "
    "while its numerical value increases from -0.8 to -0.24. "
    "If another neighbor has similarity -0.5 and at least "
    "10 co-rated items, its discounted similarity remains -0.5. "
    "The first neighbor now ranks above the second numerically.\n\n"

    "However, both remain negative and are excluded from "
    "the positive-only neighborhood selection and prediction "
    "policy used in these experiments."
)

(RESULTS / "analytical_questions.txt").write_text(
    analysis, encoding="utf-8"
)

print("\nANALYTICAL QUESTION SAVED")
print("\nCASE STUDY 3 COMPLETE")

