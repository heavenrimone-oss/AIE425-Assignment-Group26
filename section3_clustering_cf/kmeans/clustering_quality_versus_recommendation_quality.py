# Assigned Owner: Aziza Mostafa Hassan Hussein - 223105302
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26




# Section 3 - Part 1: Clustering Quality Versus Recommendation Quality

from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.common import (
    MIN_COMMON, observed_rating_statistics,
    kmeans_from_scratch, silhouette_from_scratch,
    build_user_profiles, user_similarity_table,
    rank_discounted_neighbors, predict_user_based,
    evaluate_predictions, coverage_aware_loss
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "processed"
RESULTS = ROOT / "results" / "section3" / "part1"
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 425
K_VALUES = [5, 10, 15, 20, 30, 50]
KEYS = ["user_id", "item_id"]

def save(df, name, index=False):
    df.to_csv(RESULTS / f"{name}.csv", index=index)

train = pd.read_csv(DATA / "train.csv")
validation = pd.read_csv(DATA / "target_validation.csv")
test = pd.read_csv(DATA / "target_test.csv")
targets = pd.read_csv(DATA / "target_users.csv")["user_id"].tolist()

# Task 1: User feature vectors

stats = observed_rating_statistics(train, "user_id")
features = stats[stats["rating_count"] >= MIN_COMMON].copy()
features = features.rename(columns={"average_rating": "mean_rating"})
features["log_activity"] = np.log1p(features["rating_count"])
features["rating_std"] = train.groupby("user_id")["rating"].std(ddof=0)

cols = ["mean_rating", "log_activity", "rating_std"]
assert set(targets).issubset(features.index)
save(features, "user_features", True)
print("TASK 1 COMPLETE")

# Task 2: Z-score normalization

X = features[cols].to_numpy()
mu = X.mean(axis=0)
sigma = np.sqrt(((X - mu) ** 2).mean(axis=0))
scale = np.where(sigma == 0, 1, sigma)
Z = (X - mu) / scale

save(pd.DataFrame(Z, index=features.index, columns=cols),
     "standardized_user_features", True)

save(pd.DataFrame({
    "feature": cols, "mean": mu,
    "standard_deviation": sigma, "effective_scale": scale
}), "normalization_parameters")

assert np.allclose(Z.mean(axis=0), 0)
assert np.allclose(Z.std(axis=0), np.where(sigma == 0, 0, 1))
print("TASK 2 COMPLETE")

# Tasks 3 and 4: K-means, WCSS, silhouette and cluster sizes

rows, sizes, centroids = [], [], []
assignments = pd.DataFrame(index=features.index)
silhouettes = assignments.copy()

for K in K_VALUES:
    start = perf_counter()
    labels, centers, wcss, iterations = kmeans_from_scratch(Z, K, SEED)
    fit_time = perf_counter() - start

    start = perf_counter()
    score, individual = silhouette_from_scratch(Z, labels)
    silhouette_time = perf_counter() - start

    counts = np.bincount(labels, minlength=K)
    assert counts.sum() == len(features) and np.all(counts > 0)

    assignments[f"K_{K}"] = labels
    silhouettes[f"K_{K}"] = individual

    rows.append([K, wcss, score, counts.min(), counts.max(),
                 iterations, 5, fit_time, silhouette_time])

    for c in range(K):
        sizes.append([K, c, counts[c], 100 * counts[c] / len(Z)])
        centroids.append([K, c, *centers[c]])

quality = pd.DataFrame(rows, columns=[
    "K", "WCSS", "Silhouette", "min_cluster_size",
    "max_cluster_size", "iterations", "initializations",
    "fit_seconds", "silhouette_seconds"
])

save(assignments, "cluster_assignments", True)
save(silhouettes, "user_silhouette_scores", True)
save(pd.DataFrame(sizes, columns=[
    "K", "cluster", "users", "percentage"]), "cluster_sizes")
save(pd.DataFrame(centroids, columns=[
    "K", "cluster", *[c + "_z" for c in cols]]), "cluster_centroids")

print(quality.round(4).to_string(index=False))
print("TASKS 3 AND 4 COMPLETE")

# Task 5: Elbow and silhouette plots

def plot_metric(df, metric, filename, baseline=None):
    plt.figure(figsize=(8, 5))
    plt.plot(df["K"], df[metric], marker="o")
    if baseline is not None:
        plt.axhline(baseline, linestyle="--", label="Global")
        plt.legend()
    plt.xlabel("Number of clusters (K)")
    plt.ylabel(metric)
    plt.title(f"{metric} versus K")
    plt.xticks(K_VALUES)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / f"{filename}.png", dpi=300)
    plt.close()

plot_metric(quality, "WCSS", "elbow_curve")
plot_metric(quality, "Silhouette", "silhouette_vs_k")
print("TASK 5 COMPLETE")

# Task 6: Select clustering configuration

x = (quality.K - quality.K.min()) / (quality.K.max() - quality.K.min())
y = (quality.WCSS - quality.WCSS.min()) / (quality.WCSS.max() - quality.WCSS.min())

quality["elbow_distance"] = (1 - x - y) / np.sqrt(2)

elbow_K = int(quality.loc[quality.elbow_distance.idxmax(), "K"])
silhouette_K = int(quality.loc[quality.Silhouette.idxmax(), "K"])

acceptable = quality[
    (quality.K <= elbow_K) &
    (quality.Silhouette >= 0.9 * quality.Silhouette.max())
]
selected_K = int(acceptable.K.max())

save(quality, "clustering_quality")
save(pd.DataFrame([{
    "elbow_K": elbow_K, "highest_silhouette_K": silhouette_K,
    "selected_K": selected_K
}]), "selected_clustering_configuration")

selected_labels = assignments[f"K_{selected_K}"].rename("cluster")
save(selected_labels, "selected_cluster_assignments", True)

selection_text = (
    f"Elbow K={elbow_K}; highest silhouette K={silhouette_K}. "
    f"Selected K={selected_K} using at least 90% of maximum "
    "silhouette and K no larger than the elbow. "
    "WCSS measures compactness, while silhouette also measures separation."
)
(RESULTS / "clustering_selection_explanation.txt").write_text(selection_text)

print(selection_text)
print("TASK 6 COMPLETE")

# Task 7: Cluster characterization

users = features.assign(cluster=selected_labels)
users["behavior"] = np.select(
    [users.mean_rating < 3, users.mean_rating < 4],
    ["Strict", "Moderate"], default="Generous"
)
users["is_target_user"] = users.index.isin(targets)

profile = users.groupby("cluster").agg(
    users=("rating_count", "size"),
    mean_rating=("mean_rating", "mean"),
    mean_activity=("rating_count", "mean"),
    median_activity=("rating_count", "median"),
    mean_rating_std=("rating_std", "mean"),
    target_users=("is_target_user", "sum")
)

behavior = pd.crosstab(users.cluster, users.behavior)
behavior = behavior.reindex(columns=["Strict", "Moderate", "Generous"], fill_value=0)
profile = profile.join(100 * behavior.div(behavior.sum(axis=1), axis=0))
profile["dominant_rating_behavior"] = behavior.idxmax(axis=1)

low, high = features.rating_count.quantile([1/3, 2/3])
profile["activity_description"] = np.select(
    [profile.median_activity <= low, profile.median_activity <= high],
    ["Low", "Medium"], default="High"
)

assert profile.users.sum() == len(features)
assert profile.target_users.sum() == len(targets)

save(profile, "selected_cluster_profile", True)
save(users, "selected_cluster_user_details", True)
print(profile.round(4).to_string())
print("TASK 7 COMPLETE")

# Tasks 8, 9 and 10: Global versus clustered CF

profiles, means = build_user_profiles(train)

config = pd.read_csv(
    ROOT / "results/section2/case3/best_validation_configuration.csv"
).iloc[0]

method = str(config.method)
beta, k = int(config.beta), int(config.k)
assert method == "mcs"

validation_rows, test_rows, costs = [], [], []
predictions, val_predictions, neighbor_tables = [], [], []
negative_pair = None

for K in [0] + K_VALUES:
    start = perf_counter()

    if K == 0:
        sim = user_similarity_table(profiles, means, targets)
        fit_time = 0
        approach = "Global"
    else:
        labels = assignments[f"K_{K}"]
        tables = []

        for c, members in labels.groupby(labels):
            local_targets = [u for u in targets if u in members.index]
            if local_targets:
                local_profiles = {u: profiles[u] for u in members.index}
                tables.append(user_similarity_table(local_profiles, means, local_targets))

        sim = pd.concat(tables, ignore_index=True)
        fit_time = quality.loc[quality.K == K, "fit_seconds"].iloc[0]
        approach = "Strict"

        assert (sim.target_user.map(labels) == sim.neighbor_user.map(labels)).all()

    similarity_time = perf_counter() - start
    start = perf_counter()
    neighbors = rank_discounted_neighbors(sim, method, k, beta)
    ranking_time = perf_counter() - start

    vp = predict_user_based(validation, neighbors, profiles, means, method)
    vm = evaluate_predictions(validation, vp)

    times = []
    for _ in range(3):
        start = perf_counter()
        tp = predict_user_based(test, neighbors, profiles, means, method)
        times.append(perf_counter() - start)

    tm = evaluate_predictions(test, tp)
    prediction_time = float(np.median(times))
    meta = dict(approach=approach, K=K, method=method, beta=beta, k=k)

    validation_rows.append({**meta, **vm, "selection_loss": coverage_aware_loss(vm)})
    test_rows.append({**meta, **tm})
    costs.append({
        **meta, "candidate_pairs": len(sim),
        "defined_mcs_pairs": sim.mcs.notna().sum(),
        "stored_neighbor_entries": len(neighbors),
        "kmeans_fit_seconds": fit_time,
        "similarity_seconds": similarity_time,
        "ranking_seconds": ranking_time,
        "median_prediction_seconds": prediction_time,
        "total_benchmark_seconds": fit_time + similarity_time + ranking_time + prediction_time
    })

    predictions.append(tp.assign(**meta))
    val_predictions.append(vp.assign(**meta))

    if K == 0:
        save(neighbors, "global_neighbors")
        previous = pd.read_csv(ROOT / "results/section2/case3/test_predictions.csv")
        previous = previous[(previous.method == method) &
                            (previous.beta == beta) & (previous.k == k)]
        check = previous.merge(tp, on=KEYS, suffixes=("_old", "_new"))
        assert len(check) == len(test)
        assert np.allclose(check.predicted_old, check.predicted_new, equal_nan=True)
    else:
        neighbor_tables.append(neighbors.assign(K=K))

    if K == selected_K:
        negative = sim[sim.pcc < 0].nsmallest(10, "pcc")
        save(negative, "same_cluster_negative_pearson")
        if not negative.empty:
            negative_pair = negative.iloc[0]

    print(K, approach, tm)

validation_results = pd.DataFrame(validation_rows)
test_results = pd.DataFrame(test_rows)
cost_results = pd.DataFrame(costs)

cost_results["candidate_reduction_percent"] = 100 * (
    1 - cost_results.candidate_pairs / cost_results.candidate_pairs.iloc[0]
)
cost_results["total_benchmark_speedup"] = (
    cost_results.total_benchmark_seconds.iloc[0] / cost_results.total_benchmark_seconds
)

all_predictions = pd.concat(predictions, ignore_index=True)

save(validation_results, "validation_metrics")
save(test_results, "test_metrics")
save(cost_results, "computational_cost")
save(all_predictions, "test_predictions_all_K")
save(pd.concat(val_predictions), "validation_predictions_all_K")
save(pd.concat(neighbor_tables), "strict_neighbors_all_K")

comparison = test_results.merge(cost_results, on=["approach", "K", "method", "beta", "k"])
comparison = comparison.merge(quality[["K", "WCSS", "Silhouette"]], on="K", how="left")
save(comparison, "clustering_cf_comparison")
save(comparison[comparison.K.isin([0, selected_K])], "selected_K_vs_global")

# Fair comparison on identical predicted observations

wide = all_predictions.pivot(index=KEYS, columns="K", values="predicted").reset_index()
wide = test[KEYS + ["rating"]].merge(wide, on=KEYS)

paired_rows, common_rows = [], []

def evaluate_column(data, column):
    return evaluate_predictions(data, data[KEYS + [column]].rename(columns={column: "predicted"}))

for K in K_VALUES:
    paired = wide.dropna(subset=[0, K])
    for col in [0, K]:
        paired_rows.append({
            "K": K, "approach": "Global" if col == 0 else "Strict",
            **evaluate_column(paired, col)
        })

common = wide.dropna(subset=[0] + K_VALUES)
for K in [0] + K_VALUES:
    common_rows.append({"K": K, **evaluate_column(common, K)})

common_results = pd.DataFrame(common_rows)
save(pd.DataFrame(paired_rows), "global_vs_clustered_common_support")
save(common_results, "all_K_common_support")

for metric in ["MAE", "RMSE", "Coverage", "candidate_pairs", "total_benchmark_seconds"]:
    plot_metric(comparison[comparison.K > 0], metric,
                f"clustering_{metric}", comparison.iloc[0][metric])

print(comparison.round(4).to_string(index=False))
print("TASKS 8, 9 AND 10 COMPLETE")

# Analytical Questions Q3.1 - Q3.4

best_K = validation_results[validation_results.K > 0].sort_values(
    "selection_loss"
).iloc[0].K

sil_result = test_results[test_results.K == silhouette_K].iloc[0]
selected = comparison[comparison.K == selected_K].iloc[0]
global_row = comparison.iloc[0]

q31 = (
    f"Q3.1: No. Highest silhouette occurs at K={silhouette_K}, "
    f"with test MAE={sil_result.MAE:.4f} and coverage={sil_result.Coverage:.2f}%. "
    f"The validation-based recommendation choice is K={best_K}. "
    "Silhouette measures feature-space separation, not rating accuracy."
)
if len(common):
    best_common = common_results[common_results.K > 0].sort_values("MAE").iloc[0]
    q31 += f" On {len(common)} common observations, lowest clustered MAE occurs at K={best_common.K}."

q32 = "Q3.2: Yes. Similar aggregate features do not imply similar item preferences."
if negative_pair is not None:
    q32 += (f" Users {int(negative_pair.target_user)} and "
            f"{int(negative_pair.neighbor_user)} share a cluster but have "
            f"Pearson={negative_pair.pcc:.4f}.")

q33 = (
    "Q3.3: Ratings (5,1) and (1,5) have identical means, "
    "activity and standard deviations but Pearson=-1."
)
q34 = (
    f"Q3.4: No. Selected K={selected_K} achieves MAE={selected.MAE:.4f}, "
    f"coverage={selected.Coverage:.2f}%, versus global MAE={global_row.MAE:.4f}, "
    f"coverage={global_row.Coverage:.2f}%. "
    f"Candidate reduction={selected.candidate_reduction_percent:.2f}%. "
    "Cluster compactness does not guarantee useful neighbors."
)

notes = (
    "Training-only features; fixed global neighborhoods; identical MCS, beta and k. "
    "Runtime includes K-means fitting, similarity calculation, ranking and prediction. "
    "Feature construction, silhouette evaluation, validation prediction and file I/O are excluded. "
    "Candidate reduction and measured runtime speedup are distinct."
)

(RESULTS / "analytical_questions.txt").write_text(
    "\n\n".join([q31, q32, q33, q34, notes]), encoding="utf-8"
)

print("ANALYTICAL QUESTIONS SAVED")
print("SECTION THREE - PART 1 COMPLETE")

