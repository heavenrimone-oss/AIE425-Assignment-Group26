# Assigned Owner: Habiba Ashraf Ahmed Ali - 223104844
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26




# Section 3 - Part 2: The Missing Neighbor Problem

from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

from utils.common import (
    build_user_profiles, user_similarity_table,
    rank_discounted_neighbors, predict_user_based,
    evaluate_predictions, coverage_aware_loss
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset/processed"
P1 = ROOT / "results/section3/part1"
OUT = ROOT / "results/section3/part2"
OUT.mkdir(parents=True, exist_ok=True)
KEYS = ["user_id", "item_id"]

def save(df, name):
    df.to_csv(OUT / (name + ".csv"), index=False)

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "target_test.csv")
validation = pd.read_csv(DATA / "target_validation.csv")
targets = pd.read_csv(DATA / "target_users.csv").user_id.tolist()

assignments = pd.read_csv(
    P1 / "cluster_assignments.csv", index_col="user_id"
)
K = int(pd.read_csv(
    P1 / "selected_clustering_configuration.csv"
).selected_K.iloc[0])

labels = assignments[f"K_{K}"]
cost = pd.read_csv(P1 / "computational_cost.csv")
config = cost[cost.K == 0].iloc[0]
method, beta, k = config.method, int(config.beta), int(config.k)

assert method == "mcs" and k >= 10

profiles, means = build_user_profiles(train)

global_neighbors = pd.read_csv(
    P1 / "global_neighbors.csv", float_precision="round_trip"
)
global_top = global_neighbors[global_neighbors["rank"] <= 10].copy()

assert len(targets) == 30
assert len(test) == 1865 and len(validation) == 1551
assert global_top.groupby("target_user").size().reindex(targets).eq(10).all()


# Tasks 1-4: Global Top-10, Cluster Membership and NP@10

def preservation(cluster_labels):
    detail = global_top.assign(
        target_cluster=global_top.target_user.map(cluster_labels),
        neighbor_cluster=global_top.neighbor_user.map(cluster_labels)
    )
    detail["preserved"] = detail.target_cluster == detail.neighbor_cluster

    per_user = detail.groupby("target_user").preserved.sum()
    per_user = per_user.reindex(targets).rename("preserved_neighbors").reset_index()

    per_user["NP_at_10"] = per_user.preserved_neighbors / 10
    per_user["NP_percent"] = 100 * per_user.NP_at_10
    return detail, per_user

detail, np10 = preservation(labels)

save(detail, "global_top10_cluster_membership")
save(np10, "neighbor_preservation_per_user")

np_by_K = pd.DataFrame([
    {
        "K": int(c[2:]),
        "average_NP_at_10": preservation(assignments[c])[1].NP_at_10.mean()
    }
    for c in assignments.columns if c.startswith("K_")
])

save(np_by_K, "neighbor_preservation_vs_K")

print("TASKS 1-4 COMPLETE")
print("Average NP@10:", np10.NP_at_10.mean())
print(np_by_K.round(4).to_string(index=False))


# Tasks 5-7: Lowest Preservation Users and Prediction Errors

old = pd.read_csv(
    P1 / "test_predictions_all_K.csv", float_precision="round_trip"
)

gp, sp = [
    old.loc[old.K == c, KEYS + ["predicted"]]
    for c in [0, K]
]

paired = test[KEYS + ["rating"]].merge(
    gp.rename(columns={"predicted": "global_prediction"}),
    on=KEYS, validate="one_to_one"
)

paired = paired.merge(
    sp.rename(columns={"predicted": "strict_prediction"}),
    on=KEYS, validate="one_to_one"
)

for mode in ["global", "strict"]:
    paired[f"{mode}_error"] = (
        paired.rating - paired[f"{mode}_prediction"]
    ).abs()

rows = []

for u, group in paired.groupby("user_id"):
    common = group.dropna(
        subset=["global_prediction", "strict_prediction"]
    )

    row = {"target_user": u, "common_predictions": len(common)}

    for mode in ["global", "strict"]:
        m = evaluate_predictions(
            group,
            group[KEYS + [f"{mode}_prediction"]].rename(
                columns={f"{mode}_prediction": "predicted"}
            )
        )

        row.update({
            f"{mode}_{x}": m[x]
            for x in ["MAE", "RMSE", "Coverage"]
        })

        row[f"{mode}_paired_MAE"] = common[f"{mode}_error"].mean()
        row[f"{mode}_paired_RMSE"] = np.sqrt(
            (common[f"{mode}_error"] ** 2).mean()
        )

    row["paired_MAE_increase"] = (
        row["strict_paired_MAE"] - row["global_paired_MAE"]
    )

    rows.append(row)

user_errors = np10.merge(pd.DataFrame(rows), on="target_user")

lowest = user_errors.sort_values(
    ["NP_at_10", "target_user"]
).head(5)

association = user_errors[
    ["NP_at_10", "paired_MAE_increase"]
].dropna()

corr = (
    association.NP_at_10.corr(association.paired_MAE_increase)
    if len(association) > 1 and association.nunique().min() > 1
    else np.nan
)

save(user_errors, "preservation_and_user_errors")
save(lowest, "five_lowest_preservation_users")
save(
    paired[paired.user_id.isin(lowest.target_user)],
    "five_users_prediction_evidence"
)

save(pd.DataFrame([{
    "pearson_NP_vs_paired_MAE_increase": corr,
    "users": len(association)
}]), "preservation_error_association")

print("\nFive Lowest Preservation Users:")
print(lowest.round(4).to_string(index=False))
print("NP versus paired MAE increase correlation:", corr)
print("TASKS 5-7 COMPLETE")


# Task 8: Boundary-Relaxation Strategy
# Search one additional cluster and allow at most
# 10 positive external neighbors.

Z = pd.read_csv(
    P1 / "standardized_user_features.csv", index_col="user_id"
)

centers = pd.read_csv(
    P1 / "cluster_centroids.csv"
).query("K == @K").set_index("cluster")

centers = centers[
    ["mean_rating_z", "log_activity_z", "rating_std_z"]
]

start = perf_counter()

strict_parts = [
    user_similarity_table(
        {u: profiles[u] for u in members.index},
        means,
        [u for u in targets if u in members.index]
    )
    for _, members in labels.groupby(labels)
    if members.index.isin(targets).any()
]

strict_sim = pd.concat(strict_parts, ignore_index=True)
strict_seconds = perf_counter() - start

assert len(strict_sim) == int(
    cost.loc[cost.K == K, "candidate_pairs"].iloc[0]
)

start = perf_counter()
external_parts, search_rows = [], []

for u in targets:
    d2 = (
        (centers - Z.loc[u].to_numpy()) ** 2
    ).sum(axis=1).drop(labels.loc[u])

    other = d2.sort_index().idxmin()
    members = labels[labels == other].index

    external_profiles = {v: profiles[v] for v in members}
    external_profiles[u] = profiles[u]

    external_parts.append(
        user_similarity_table(external_profiles, means, [u])
    )

    search_rows.append({
        "target_user": u,
        "own_cluster": labels.loc[u],
        "searched_cluster": other,
        "external_candidates": len(members)
    })

external_sim = pd.concat(external_parts, ignore_index=True)
external_seconds = perf_counter() - start

assert (
    external_sim.target_user.map(labels)
    != external_sim.neighbor_user.map(labels)
).all()

assert len(external_sim) == sum(
    r["external_candidates"] for r in search_rows
)

start = perf_counter()

strict_ranked = rank_discounted_neighbors(
    strict_sim, method, k, beta
)

external_ranked = rank_discounted_neighbors(
    external_sim, method, min(10, k), beta
)

relaxed = pd.concat(
    [strict_ranked, external_ranked], ignore_index=True
)

relaxed = relaxed.sort_values(
    ["target_user", "similarity", "neighbor_user"],
    ascending=[True, False, True]
).groupby("target_user").head(k).copy()

relaxed["rank"] = relaxed.groupby("target_user").cumcount() + 1

relaxed["external"] = (
    relaxed.target_user.map(labels)
    != relaxed.neighbor_user.map(labels)
)

assert relaxed.groupby("target_user").external.sum().le(10).all()
assert not relaxed.duplicated(["target_user", "neighbor_user"]).any()

ranking_seconds = perf_counter() - start

save(pd.DataFrame(search_rows), "external_cluster_search")
save(relaxed, "relaxed_neighbors")

print("TASK 8 COMPLETE")


# Task 9: Strict versus Boundary-Relaxed Clustering

strict_check = predict_user_based(
    test, strict_ranked, profiles, means, method
)

check = sp.merge(
    strict_check, on=KEYS,
    suffixes=("_old", "_new"),
    validate="one_to_one"
)

assert len(check) == len(test)
assert np.allclose(
    check.predicted_old, check.predicted_new, equal_nan=True
)

vp = predict_user_based(
    validation, relaxed, profiles, means, method
)

times = []

for _ in range(3):
    start = perf_counter()
    rp = predict_user_based(
        test, relaxed, profiles, means, method
    )
    times.append(perf_counter() - start)

vm = evaluate_predictions(validation, vp)

fit = float(
    cost.loc[cost.K == K, "kmeans_fit_seconds"].iloc[0]
)

prediction_time = float(np.median(times))

relaxed_cost = {
    "approach": "Relaxed",
    "K": K, "method": method, "beta": beta, "k": k,
    "candidate_pairs": len(strict_sim) + len(external_sim),
    "external_candidate_pairs": len(external_sim),
    "defined_mcs_pairs": int(
        strict_sim.mcs.notna().sum()
        + external_sim.mcs.notna().sum()
    ),
    "stored_neighbor_entries": len(relaxed),
    "kmeans_fit_seconds": fit,
    "similarity_seconds": strict_seconds + external_seconds,
    "external_search_seconds": external_seconds,
    "ranking_seconds": ranking_seconds,
    "median_prediction_seconds": prediction_time,
    "total_benchmark_seconds": (
        fit + strict_seconds + external_seconds
        + ranking_seconds + prediction_time
    )
}

relaxed_cost["candidate_reduction_percent"] = 100 * (
    1 - relaxed_cost["candidate_pairs"] / config.candidate_pairs
)

relaxed_cost["total_benchmark_speedup"] = (
    config.total_benchmark_seconds
    / relaxed_cost["total_benchmark_seconds"]
)

benchmark = cost[cost.K.isin([0, K])].copy()
benchmark["external_candidate_pairs"] = 0
benchmark["external_search_seconds"] = 0.0

benchmark = pd.concat(
    [benchmark, pd.DataFrame([relaxed_cost])],
    ignore_index=True
)

metrics = pd.DataFrame([
    {"approach": name, **evaluate_predictions(test, p)}
    for name, p in [
        ("Global", gp), ("Strict", sp), ("Relaxed", rp)
    ]
])

comparison = benchmark.merge(
    metrics, on="approach", validate="one_to_one"
)

common = paired.merge(
    rp[KEYS + ["predicted"]].rename(
        columns={"predicted": "relaxed_prediction"}
    ),
    on=KEYS, validate="one_to_one"
).dropna(subset=[
    "global_prediction", "strict_prediction", "relaxed_prediction"
])

common_metrics = pd.DataFrame([
    {
        "approach": mode.title(),
        **evaluate_predictions(
            common,
            common[KEYS + [f"{mode}_prediction"]].rename(
                columns={f"{mode}_prediction": "predicted"}
            )
        )
    }
    for mode in ["global", "strict", "relaxed"]
])

save(comparison, "strict_relaxed_comparison")
save(common_metrics, "common_support_comparison")
save(rp, "relaxed_test_predictions")
save(vp, "relaxed_validation_predictions")

save(pd.DataFrame([{
    "approach": "Relaxed",
    **vm,
    "selection_loss": coverage_aware_loss(vm)
}]), "relaxed_validation_metrics")

print("\nStrict versus Relaxed Comparison:")

print(comparison[[
    "approach", "MAE", "RMSE", "Coverage",
    "candidate_pairs", "external_candidate_pairs",
    "total_benchmark_seconds"
]].round(4).to_string(index=False))

print("\nCommon-Support Comparison:")
print(common_metrics.round(4).to_string(index=False))
print("TASK 9 COMPLETE")


# Analytical Questions Q3.5 - Q3.8

inside = strict_ranked.groupby("target_user").similarity.min()

example = detail[~detail.preserved].copy()
example["inside_similarity"] = example.target_user.map(inside)

example = example[
    example.similarity > example.inside_similarity
].sort_values("similarity", ascending=False)

save(example.head(5), "cross_cluster_similarity_examples")

q35 = (
    "Q3.5: Yes. Aggregate feature similarity does not "
    "guarantee agreement on individual items."
)

if not example.empty:
    e = example.iloc[0]
    q35 += (
        f" User {int(e.target_user)} has outside neighbor "
        f"{int(e.neighbor_user)} with discounted MCS "
        f"{e.similarity:.4f}, above an inside neighbor "
        f"score of {e.inside_similarity:.4f}."
    )

q36 = (
    "Q3.6: Not necessarily. Even 80% fewer comparisons "
    "may lose useful neighbors. "
    f"K={K} preserves {np10.NP_percent.mean():.2f}% "
    f"of global top-10 neighbors on average. "
    f"Association with paired error change is r={corr:.4f}. "
    "This is descriptive, not causal."
)

a = comparison.set_index("approach")
b = common_metrics.set_index("approach")

q37 = (
    "Q3.7: No. Restoring neighbors can help or hurt predictions. "
    f"Strict/Relaxed MAE: {a.loc['Strict','MAE']:.4f}/"
    f"{a.loc['Relaxed','MAE']:.4f}. "
    f"On {len(common)} shared observations: "
    f"{b.loc['Strict','MAE']:.4f}/"
    f"{b.loc['Relaxed','MAE']:.4f}. "
    f"Coverage: {a.loc['Strict','Coverage']:.2f}%/"
    f"{a.loc['Relaxed','Coverage']:.2f}%."
)

q38 = (
    "Q3.8: More clusters usually restrict candidate pools, "
    "but partitions need not be nested. Observed NP@10: "
    + ", ".join(
        f"K={int(r.K)}: {100*r.average_NP_at_10:.2f}%"
        for r in np_by_K.itertuples()
    ) + "."
)

notes = (
    "Boundary policy fixed before test comparison: "
    "one nearest external cluster, at most 10 external neighbors, "
    "same discounted MCS and k. Search time includes identifying "
    "the external cluster and computing its similarities. "
    "Global and strict benchmark times come from Part 1; "
    "relaxed is measured separately."
)

(OUT / "analytical_questions.txt").write_text(
    "\n\n".join([q35, q36, q37, q38, notes]),
    encoding="utf-8"
)

print("\nAnalytical Questions:")
print("\n".join([q35, q36, q37, q38]))
print("ANALYTICAL QUESTIONS SAVED")
print("SECTION THREE - PART 2 COMPLETE")

