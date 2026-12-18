# Assigned Owner: Whole Group
# AIE425 Intelligent Recommender Systems - Fall 2026-2027
# Assignment 1 - Group 26
# Team members and student IDs:
# Heaven Rimone Rezk - 223104702
# Habiba Ashraf Ahmed Ali - 223104844
# Aziza Mostafa Hassan Hussein - 223105302

  

# 2.3. Experimental preparation

from pathlib import Path
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix, save_npz


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "ml-1m"
PROCESSED = ROOT / "dataset" / "processed"

PROCESSED.mkdir(parents=True, exist_ok=True)

# Requirement 8: Fixed random seed
SEED = 425
rng = np.random.default_rng(SEED)


# ============================================================
# Requirement 1: Remove duplicate and invalid user-item
# rating records and document conflict resolution
# ============================================================

ratings = pd.read_csv(
    DATASET / "ratings.dat",
    sep="::",
    engine="python",
    names=["user_id", "item_id", "rating", "timestamp"]
)

original_count = len(ratings)

# Convert columns to numeric values
for column in ratings.columns:
    ratings[column] = pd.to_numeric(
        ratings[column], errors="coerce"
    )

# Identify valid records
valid = pd.Series(
    np.isfinite(ratings.to_numpy()).all(axis=1),
    index=ratings.index
)

valid &= ratings["user_id"] > 0
valid &= ratings["item_id"] > 0
valid &= ratings["rating"].between(1, 5)
valid &= ratings["timestamp"] >= 0

for column in ratings.columns:
    valid &= ratings[column] % 1 == 0

invalid_count = int((~valid).sum())
ratings = ratings.loc[valid].copy()

# Conflict resolution:
# Keep the most recent rating for each user-item pair.
# If timestamps are equal, keep the last source record.

ratings = ratings.sort_values("timestamp", kind="stable")

duplicate_count = int(
    ratings.duplicated(
        ["user_id", "item_id"], keep="last"
    ).sum()
)

ratings = ratings.drop_duplicates(
    ["user_id", "item_id"], keep="last"
)

ratings = ratings.astype("int64")

ratings = ratings.sort_values(
    ["user_id", "item_id"]
).reset_index(drop=True)

ratings.to_csv(
    PROCESSED / "clean_ratings.csv", index=False
)

print("\nRequirement 1: Data Cleaning")
print("Original ratings:", original_count)
print("Invalid ratings:", invalid_count)
print("Duplicates removed:", duplicate_count)
print("Clean ratings:", len(ratings))


# ============================================================
# Requirement 2: Construct a sparse user-item rating matrix
# ============================================================

users = pd.Index(sorted(ratings["user_id"].unique()))
items = pd.Index(sorted(ratings["item_id"].unique()))

n_users = len(users)
n_items = len(items)


def create_rating_matrix(data):
    row_indices = users.get_indexer(data["user_id"])
    col_indices = items.get_indexer(data["item_id"])

    return csr_matrix(
        (
            data["rating"].to_numpy(dtype=float),
            (row_indices, col_indices)
        ),
        shape=(n_users, n_items)
    )


rating_matrix = create_rating_matrix(ratings)

save_npz(
    PROCESSED / "rating_matrix.npz",
    rating_matrix
)

pd.DataFrame({
    "user_id": users,
    "user_index": range(n_users)
}).to_csv(PROCESSED / "user_index.csv", index=False)

pd.DataFrame({
    "item_id": items,
    "item_index": range(n_items)
}).to_csv(PROCESSED / "item_index.csv", index=False)

print("\nRequirement 2: Sparse Rating Matrix")
print("Users:", n_users)
print("Items:", n_items)
print("Matrix shape:", rating_matrix.shape)
print("Observed ratings:", rating_matrix.nnz)

# Unstored entries represent missing ratings,
# not actual ratings of zero.


# ============================================================
# Requirement 3: Reserve 20% of observed ratings
# as a fixed test set
# ============================================================

# Randomly shuffle rating records using seed 425.
shuffled = ratings.iloc[
    rng.permutation(len(ratings))
]

# Protect at least one observation for every user and item.
# Protected observations must remain in the training set.

protected_users = shuffled.drop_duplicates(
    "user_id"
).index

protected_items = shuffled.drop_duplicates(
    "item_id"
).index

protected = protected_users.union(protected_items)

available = shuffled.loc[
    ~shuffled.index.isin(protected)
].index.to_numpy()

test_size = round(0.20 * len(ratings))
remaining_size = len(ratings) - test_size

validation_size = round(0.20 * remaining_size)

if len(available) < test_size + validation_size:
    raise ValueError(
        "Insufficient observations for the required split."
    )

test_indices = available[:test_size]

test = ratings.loc[test_indices].copy()

remaining = ratings.drop(index=test_indices)

print("\nRequirement 3: Fixed Test Set")
print("Test ratings:", len(test))
print("Remaining observations:", len(remaining))


# ============================================================
# Requirement 4: Reserve 20% of the remaining training
# observations as validation data
# ============================================================

validation_indices = available[
    test_size:test_size + validation_size
]

validation = ratings.loc[validation_indices].copy()

train = remaining.drop(
    index=validation_indices
).copy()

# Verify that there is no overlap between the splits.

assert set(train.index).isdisjoint(validation.index)
assert set(train.index).isdisjoint(test.index)
assert set(validation.index).isdisjoint(test.index)

assert len(train) + len(validation) + len(test) == len(ratings)

# Verify that all evaluation users and items
# are represented in the final training set.

assert set(test["user_id"]).issubset(train["user_id"])
assert set(test["item_id"]).issubset(train["item_id"])

assert set(validation["user_id"]).issubset(train["user_id"])
assert set(validation["item_id"]).issubset(train["item_id"])

# Save fixed data splits.

train.to_csv(PROCESSED / "train.csv", index=False)

validation.to_csv(
    PROCESSED / "validation.csv", index=False
)

test.to_csv(PROCESSED / "test.csv", index=False)

train_matrix = create_rating_matrix(train)

save_npz(
    PROCESSED / "train_matrix.npz",
    train_matrix
)

print("\nRequirement 4: Validation Set")
print("Training ratings:", len(train))
print("Validation ratings:", len(validation))
print("Test ratings:", len(test))
print("Split verification: Passed")
print("User and item representation: Passed")


# ============================================================
# Target User Selection
# ============================================================

# Each selected user must have:
# - At least 60 training ratings
# - At least 15 eligible test ratings
# - Representation across different activity levels

training_counts = train.groupby("user_id").size().rename(
    "training_ratings"
)

test_counts = test.groupby("user_id").size().rename(
    "eligible_test_ratings"
)

user_activity = pd.concat(
    [training_counts, test_counts], axis=1
).fillna(0).astype(int).reset_index()

# Zero here means zero observations in a split,
# not a zero-valued rating.

eligible_users = user_activity[
    (user_activity["training_ratings"] >= 60)
    & (user_activity["eligible_test_ratings"] >= 15)
].copy()

eligible_users = eligible_users.sort_values(
    ["training_ratings", "user_id"]
).reset_index(drop=True)

print("\nEligible users:", len(eligible_users))

# Divide eligible users into three activity groups
# using their training rating counts.

activity_groups = np.array_split(
    eligible_users.index.to_numpy(), 3
)

selected = []

for group, label in zip(
    activity_groups, ["Low", "Medium", "High"]
):
    if len(group) < 10:
        raise ValueError(
            f"Insufficient eligible users in {label} group."
        )

    selected_indices = rng.choice(
        group, size=10, replace=False
    )

    chosen = eligible_users.loc[selected_indices].copy()
    chosen["activity_group"] = label

    selected.append(chosen)

target_users = pd.concat(
    selected, ignore_index=True
)

assert len(target_users) == 30
assert target_users["user_id"].nunique() == 30

assert target_users["training_ratings"].min() >= 60
assert target_users["eligible_test_ratings"].min() >= 15

target_users.to_csv(
    PROCESSED / "target_users.csv", index=False
)

print("\nSelected Target Users")
print(target_users.to_string(index=False))

print("\nActivity Distribution")
print(target_users["activity_group"].value_counts())


# ============================================================
# Requirement 5: Use the same test observations
# for all comparable prediction methods
# ============================================================

target_test = test[
    test["user_id"].isin(target_users["user_id"])
].copy()

target_validation = validation[
    validation["user_id"].isin(target_users["user_id"])
].copy()

target_test.to_csv(
    PROCESSED / "target_test.csv", index=False
)

target_validation.to_csv(
    PROCESSED / "target_validation.csv", index=False
)

print("\nRequirement 5: Consistent Evaluation Data")
print("Target users:", len(target_users))
print("Target validation ratings:", len(target_validation))
print("Target test ratings:", len(target_test))


# ============================================================
# Requirement 8: Report the exact data-splitting procedure
# ============================================================

print("\nRequirement 8: Reproducibility")
print("Random seed:", SEED)
print("Split method: Random permutation with protected ratings")

print("Training percentage:", 100 * len(train) / len(ratings))
print("Validation percentage:", 100 * len(validation) / len(ratings))
print("Test percentage:", 100 * len(test) / len(ratings))

print("\nDATA PREPARATION COMPLETE")

