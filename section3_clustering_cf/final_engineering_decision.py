# Assigned Owner: Whole Group
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26
# Team members and student IDs:
# Heaven Rimone Rezk - 223104702
# Habiba Ashraf Ahmed Ali - 223104844
# Aziza Mostafa Hassan Hussein - 223105302


# Section 3 - Part 4: Final Engineering Decision

from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

from utils.common import (
    build_user_profiles, item_similarity_arrays,
    rank_item_neighbors, predict_item_based,
    evaluate_predictions, coverage_aware_loss
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/processed"
S2 = ROOT / "results/section2"
S3 = ROOT / "results/section3"
OUT = S3 / "part4"
OUT.mkdir(parents=True, exist_ok=True)
KEYS = ["user_id", "item_id"]

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "target_test.csv")
validation = pd.read_csv(DATA / "target_validation.csv")
profiles, means = build_user_profiles(train)

# Task 1: Global Item-Based CF benchmark

config = pd.read_csv(
    S2 / "consolidated/best_configuration_per_approach.csv"
).query("approach == 'Item-Based'").iloc[0]

beta, k = int(config.beta), int(config.k)

start = perf_counter()
targets, items, overlaps, scores = item_similarity_arrays(
    train, means, train.item_id.unique()
)
similarity_time = perf_counter() - start

start = perf_counter()
neighbors = rank_item_neighbors(
    targets, items, overlaps, scores, k, beta
)
ranking_time = perf_counter() - start

times = []
for _ in range(3):
    start = perf_counter()
    ip = predict_item_based(test, neighbors, profiles, means)
    times.append(perf_counter() - start)

prediction_time = float(np.median(times))
vp = predict_item_based(validation, neighbors, profiles, means)

old = pd.read_csv(S2 / "item_based/case2/test_predictions.csv")
old = old[(old.beta == beta) & (old.k == k)]
check = old.merge(ip, on=KEYS, suffixes=("_old", "_new"))

assert len(check) == len(test)
assert np.allclose(check.predicted_old, check.predicted_new, equal_nan=True)

print("Item-based consistency check: Passed")

# Task 2: Final comparison of all four approaches

comparison = pd.read_csv(S3 / "part3/measured_complexity.csv")
theory = pd.read_csv(S3 / "part3/theoretical_complexity.csv")

comparison["estimated_score_memory_MiB"] = (
    comparison.candidate_pairs * 8 / 1024**2
)

item_pairs = len(items) * (len(items) - 1)

item_row = {
    "approach": "Item-Based",
    "method": "adjusted_cosine", "beta": beta, "k": k,
    **evaluate_predictions(test, ip),
    "candidate_pairs": item_pairs,
    "similarity_seconds": similarity_time,
    "ranking_seconds": ranking_time,
    "median_prediction_seconds": prediction_time,
    "total_benchmark_seconds":
        similarity_time + ranking_time + prediction_time,
    "estimated_score_memory_MiB": item_pairs * 8 / 1024**2
}

comparison = pd.concat(
    [comparison, pd.DataFrame([item_row])],
    ignore_index=True
)

# Common-support comparison across all four approaches

p1 = pd.read_csv(S3 / "part1/test_predictions_all_K.csv")
K = int(pd.read_csv(
    S3 / "part1/selected_clustering_configuration.csv"
).selected_K.iloc[0])

predictions = {
    "Global": p1[p1.K == 0],
    "Strict": p1[p1.K == K],
    "Relaxed": pd.read_csv(S3 / "part2/relaxed_test_predictions.csv"),
    "Item-Based": ip
}

common = test[KEYS + ["rating"]].copy()

for name, pred in predictions.items():
    common = common.merge(
        pred[KEYS + ["predicted"]].rename(columns={"predicted": name}),
        on=KEYS, validate="one_to_one"
    )

common = common.dropna()

common_results = pd.DataFrame([
    {
        "approach": name,
        **evaluate_predictions(
            common,
            common[KEYS + [name]].rename(columns={name: "predicted"})
        )
    }
    for name in predictions
])

# Validation-based selection with an efficiency tolerance

v1 = pd.read_csv(S3 / "part1/validation_metrics.csv")
v2 = pd.read_csv(S3 / "part2/relaxed_validation_metrics.csv")

selection = pd.concat([
    v1[v1.K.isin([0, K])][["approach", "selection_loss"]],
    v2[["approach", "selection_loss"]],
    pd.DataFrame([{
        "approach": "Item-Based",
        "selection_loss": coverage_aware_loss(
            evaluate_predictions(validation, vp)
        )
    }])
], ignore_index=True)

selection = selection.merge(
    comparison[["approach", "total_benchmark_seconds"]],
    on="approach"
)

# Engineering heuristic: minimize runtime among methods
# within 5% of the best validation selection loss.

# The decision uses the number of similarity comparisons (candidate pairs),
# which is identical on every computer. Measured runtime depends on the
# hardware, so it is reported as supporting evidence and is not used to decide.
limit = 1.05 * selection.selection_loss.min()
eligible = selection[selection.selection_loss <= limit].merge(
    comparison[["approach", "candidate_pairs"]], on="approach"
)
chosen = eligible.sort_values(
    ["candidate_pairs", "total_benchmark_seconds"]
).iloc[0].approach
fastest_measured = eligible.sort_values(
    "total_benchmark_seconds"
).iloc[0].approach

runtime_note = ""
if fastest_measured != chosen:
    runtime_note = (
        f"Note: on this machine {fastest_measured} had the shortest measured\n"
        f"runtime among the eligible configurations. Runtime depends on the\n"
        f"hardware and on fixed clustering overhead, which is why the decision\n"
        f"is based on the hardware-independent comparison count."
    )

limitations = {
    "Global": "High similarity computation cost.",
    "Strict": "May exclude highly similar users outside the cluster.",
    "Relaxed": "Additional external search cost and boundary-policy sensitivity.",
    "Item-Based": "Expensive item-pair computation and lower observed coverage."
}

comparison["limitations"] = comparison.approach.map(limitations)

comparison.to_csv(OUT / "final_comparison.csv", index=False)
common_results.to_csv(OUT / "common_support.csv", index=False)
selection.to_csv(OUT / "validation_selection.csv", index=False)

print("\nFinal Engineering Comparison:")
print(comparison[[
    "approach", "MAE", "RMSE", "Coverage",
    "candidate_pairs", "total_benchmark_seconds",
    "estimated_score_memory_MiB"
]].round(4).to_string(index=False))

print("\nCommon-Support Comparison:")
print(common_results.round(4).to_string(index=False))

print("\nValidation Selection:")
print(selection.round(4).to_string(index=False))

print("\nRecommended Configuration:", chosen)

# Tasks 3 and 4: Generalization and engineering decision

b = comparison.set_index("approach")
g, s, r = b.loc["Global"], b.loc["Strict"], b.loc["Relaxed"]
c = b.loc[chosen]

answer = f"""
FINAL ENGINEERING DECISION

Recommended configuration: {chosen}

Selection criterion:
Among the configurations within 5% of the minimum coverage-aware
validation selection loss, choose the one needing the fewest
similarity comparisons. Comparison counts are identical on every
computer, whereas measured runtimes depend on the hardware, so
runtimes are reported as supporting evidence and do not decide.
This tolerance is a documented engineering heuristic.
{runtime_note}

Selected configuration:
MAE: {c.MAE:.4f}
RMSE: {c.RMSE:.4f}
Coverage: {c.Coverage:.2f}%
Candidate comparisons: {int(c.candidate_pairs)}
Measured runtime: {c.total_benchmark_seconds:.4f} seconds.

Is the cheapest solution necessarily the best?
No.

Quantitative evidence:

1. Strict clustering reduces candidate comparisons from
   {int(g.candidate_pairs)} to {int(s.candidate_pairs)},
   but MAE changes from {g.MAE:.4f} to {s.MAE:.4f}.

2. Boundary relaxation changes coverage from
   {s.Coverage:.2f}% to {r.Coverage:.2f}% and MAE
   from {s.MAE:.4f} to {r.MAE:.4f}.

3. Relaxed CF requires {r.total_benchmark_seconds:.4f}s
   compared with {g.total_benchmark_seconds:.4f}s for global CF.

4. At K=15, theoretical dense similarity memory is reduced
   from {theory.global_memory_MiB.iloc[0]:.2f} MiB to
   {theory.loc[theory.K == K, 'cluster_memory_MiB'].iloc[0]:.2f} MiB.

Dataset-specific conclusions:
The numerical results, selected configuration and optimal
clustering granularity depend on MovieLens 1M, the split,
the target users and the chosen experimental parameters.

Generalizable conclusions:
Clustering can reduce candidate comparisons.
Similar aggregate rating behavior does not guarantee
similar item preferences. Accuracy, coverage, memory
and runtime must be considered together.

Principal limitations:
{limitations[chosen]}
Only 30 target users were evaluated.
The item-based method used a smaller tested neighborhood size.
Memory values estimate float64 score storage, not actual RAM.
User-based computations cover 30 target users, whereas
item-based computation covers all training items.
Runtime includes different workload scopes and is not a
universal algorithm-speed comparison.
The decision rule is retrospective and was not preregistered.
"""

(OUT / "final_recommendation.txt").write_text(
    answer, encoding="utf-8"
)

print(answer)
print("SECTION THREE - PART 4 COMPLETE")
print("ALL ASSIGNMENT EXPERIMENTS COMPLETE")

