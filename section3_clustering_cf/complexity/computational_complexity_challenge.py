# Assigned Owner: Heaven Rimone Rezk - 223104702
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26




# Section 3 - Part 3: Computational Complexity Challenge

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / "results/section3/part1"
P2 = ROOT / "results/section3/part2"
OUT = ROOT / "results/section3/part3"
OUT.mkdir(parents=True, exist_ok=True)

assignments = pd.read_csv(P1 / "cluster_assignments.csv")
part1 = pd.read_csv(P1 / "clustering_cf_comparison.csv")
benchmark = pd.read_csv(P2 / "strict_relaxed_comparison.csv")

K = int(pd.read_csv(
    P1 / "selected_clustering_configuration.csv"
).selected_K.iloc[0])

m = len(assignments)

def pairs(n):
    return n * (n - 1) // 2

def mib(entries):
    return entries * 8 / (1024 ** 2)


# Tasks 1-4: Theoretical comparison counts

global_pairs = pairs(m)
global_memory = mib(m * m)
rows = []

for col in assignments.columns:
    if not col.startswith("K_"):
        continue

    clusters = int(col[2:])
    sizes = assignments[col].value_counts().tolist()
    cluster_pairs = sum(pairs(n) for n in sizes)

    # Minimum theoretical cost for balanced clusters
    q, r = divmod(m, clusters)
    balanced_pairs = r * pairs(q + 1) + (clusters - r) * pairs(q)

    rows.append({
        "K": clusters,
        "global_pairs": global_pairs,
        "cluster_pairs": cluster_pairs,
        "reduction_percent": 100 * (1 - cluster_pairs / global_pairs),
        "reduction_factor": global_pairs / cluster_pairs,
        "global_memory_MiB": global_memory,
        "cluster_memory_MiB": mib(sum(n * n for n in sizes)),
        "balanced_cluster_pairs": balanced_pairs,
        "imbalance_extra_pairs": cluster_pairs - balanced_pairs,
        "min_cluster_size": min(sizes),
        "max_cluster_size": max(sizes)
    })

theory = pd.DataFrame(rows).sort_values("K")
theory.to_csv(OUT / "theoretical_complexity.csv", index=False)

print("Global theoretical pairs:", global_pairs)
print(theory.round(4).to_string(index=False))
print("TASKS 1-4 COMPLETE")


# Tasks 5-6: Actual runtime and comparison reductions

g = benchmark.set_index("approach").loc["Global"]

benchmark["actual_pair_reduction_percent"] = 100 * (
    1 - benchmark.candidate_pairs / g.candidate_pairs
)

benchmark["similarity_time_reduction_percent"] = 100 * (
    1 - benchmark.similarity_seconds / g.similarity_seconds
)

benchmark["runtime_reduction_percent"] = 100 * (
    1 - benchmark.total_benchmark_seconds / g.total_benchmark_seconds
)

benchmark["speedup"] = (
    g.total_benchmark_seconds / benchmark.total_benchmark_seconds
)

print("TASKS 5-6 COMPLETE")


# Task 7: Memory estimates using 64-bit floats

benchmark["target_score_storage_MiB"] = benchmark.candidate_pairs.map(mib)

selected = theory[theory.K == K].iloc[0]

print("Global dense memory MiB:", global_memory)
print("Strict dense memory MiB:", selected.cluster_memory_MiB)
print("TASK 7 COMPLETE")


# Tasks 8-9: Cluster imbalance and increasing K

trend = theory.merge(
    part1[part1.K > 0],
    on="K", validate="one_to_one"
)

trend.to_csv(OUT / "complexity_vs_K.csv", index=False)

print("\nEfficiency versus K:")
print(trend[[
    "K", "cluster_pairs", "candidate_pairs",
    "imbalance_extra_pairs", "cluster_memory_MiB",
    "MAE", "RMSE", "Coverage", "total_benchmark_seconds"
]].round(4).to_string(index=False))

print("TASKS 8-9 COMPLETE")


# Task 10: Offline versus online costs

benchmark["offline_seconds"] = (
    benchmark.kmeans_fit_seconds
    + benchmark.similarity_seconds
    + benchmark.ranking_seconds
)

benchmark["online_batch_seconds"] = (
    benchmark.median_prediction_seconds
)

benchmark["online_ms_per_request"] = (
    1000 * benchmark.online_batch_seconds / benchmark.requested
)

benchmark.to_csv(OUT / "measured_complexity.csv", index=False)

print("\nMeasured Global, Strict and Relaxed Comparison:")

print(benchmark[[
    "approach", "candidate_pairs", "MAE", "RMSE", "Coverage",
    "offline_seconds", "online_batch_seconds",
    "total_benchmark_seconds", "speedup",
    "target_score_storage_MiB"
]].round(4).to_string(index=False))

print("TASK 10 COMPLETE")


# Analytical Questions Q3.9 - Q3.12

b = benchmark.set_index("approach")
s = b.loc["Strict"]
r = b.loc["Relaxed"]

q39 = (
    "Q3.9: Similarity calculations are only one component "
    "of total runtime. Clustering, ranking and prediction "
    "introduce additional costs. "
    f"At K={K}, theoretical pair reduction is "
    f"{selected.reduction_percent:.2f}%, while measured "
    f"total runtime reduction is {s.runtime_reduction_percent:.2f}%."
)

q310 = (
    "Q3.10: Yes. More clusters reduce candidate comparisons "
    "but may exclude useful neighbors. "
    f"K=5 MAE={trend.loc[trend.K == 5, 'MAE'].iloc[0]:.4f}; "
    f"K=50 MAE={trend.loc[trend.K == 50, 'MAE'].iloc[0]:.4f}."
)

q311 = (
    "Q3.11: Comparison counts depend on squared cluster sizes. "
    "Unequal clusters generally require more comparisons "
    "than balanced clusters with the same K. "
    f"For K={K}, actual theoretical pairs are "
    f"{int(selected.cluster_pairs)}, compared with "
    f"{int(selected.balanced_cluster_pairs)} for balanced clusters."
)

q312 = (
    "Q3.12: Clustering can introduce more overhead than it saves "
    "when datasets are small, clustering is repeated frequently, "
    "or the number of prediction requests is low. "
    f"Strict speedup={s.speedup:.2f}x; "
    f"relaxed speedup={r.speedup:.2f}x in this experiment."
)

notes = (
    "Theoretical comparisons count unordered pairs across all users. "
    "Measured comparisons count directed target-to-candidate pairs "
    "for the same 30 evaluation users. These scopes are different. "
    "Dense memory assumes one float64 score per matrix entry, "
    "including diagonals. Target score storage estimates one float64 "
    "per examined directed pair; actual memory is not measured. "
    "Runtime values reuse the actual benchmarks from Parts 1 and 2. "
    "Offline time includes fitting, similarity and ranking. "
    "Online time is the median prediction time for the test batch. "
    "Feature construction, silhouette, validation and file I/O "
    "are excluded from the benchmark."
)

(OUT / "analytical_questions.txt").write_text(
    "\n\n".join([q39, q310, q311, q312, notes]),
    encoding="utf-8"
)

print("\nANALYTICAL QUESTIONS SAVED")
print("SECTION THREE - PART 3 COMPLETE")

