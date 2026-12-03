from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
VAL_SHARE = 0.15
TEST_SHARE = 0.15

DATASETS = [
    ROOT / "data" / "f1_race_states_combined_2021_2026.csv",
    ROOT / "rl" / "data" / "f1_race_states_rl_2021_2026.csv",
]
MASTER_SPLIT_CSV = ROOT / "rl" / "data" / "master_race_splits_70_15_15.csv"


def main() -> None:
    # Load both datasets read-only to find shared races
    frames = [pd.read_csv(p, low_memory=False) for p in DATASETS]
    race_sets = [set(zip(df["Year"], df["GrandPrix"])) for df in frames]
    shared_races = sorted(race_sets[0] & race_sets[1])
    extra_races = sorted((race_sets[0] | race_sets[1]) - set(shared_races))

    # Randomly assign shared races 70/15/15 per year for balanced eras
    rng = np.random.default_rng(SEED)
    shared_df = pd.DataFrame(shared_races, columns=["Year", "GrandPrix"])
    split_rows: list[tuple[int, str, str]] = []

    for year, grp in shared_df.groupby("Year", sort=True):
        gps = grp["GrandPrix"].to_numpy()
        rng.shuffle(gps)
        n_val = max(1, round(len(gps) * VAL_SHARE))
        n_test = max(1, round(len(gps) * TEST_SHARE))

        for gp in gps[:n_test]:
            split_rows.append((int(year), str(gp), "test"))
        for gp in gps[n_test : n_test + n_val]:
            split_rows.append((int(year), str(gp), "validation"))
        for gp in gps[n_test + n_val :]:
            split_rows.append((int(year), str(gp), "training"))

    # Route dataset-only races into training so val/test stay 100% identical
    for year, gp in extra_races:
        split_rows.append((int(year), str(gp), "training"))

    splits_df = (
        pd.DataFrame(split_rows, columns=["Year", "GrandPrix", "Split"])
        .sort_values(["Year", "GrandPrix"])
        .reset_index(drop=True)
    )
    splits_df.to_csv(MASTER_SPLIT_CSV, index=False)

    # Export separate training, validation, and test CSVs without touching originals
    for path, df in zip(DATASETS, frames):
        merged = df.merge(splits_df, on=["Year", "GrandPrix"], how="left", validate="m:1")
        assert merged["Split"].notna().all(), f"Unassigned race in {path.name}"

        print(f"\n=== {path.relative_to(ROOT)} ===")
        for split in ("training", "validation", "test"):
            sub = merged[merged["Split"] == split].drop(columns=["Split"])
            out_path = path.with_name(f"{path.stem}_{split}.csv")
            sub.to_csv(out_path, index=False)
            n_races = sub[["Year", "GrandPrix"]].drop_duplicates().shape[0]
            print(f"  {out_path.name:54s} | {n_races:3d} races | {len(sub):7,d} rows")

    # Verify zero race leakage across splits
    split_sets = {
        s: set(zip(splits_df.loc[splits_df["Split"] == s, "Year"], splits_df.loc[splits_df["Split"] == s, "GrandPrix"]))
        for s in ("training", "validation", "test")
    }
    assert not (split_sets["training"] & split_sets["validation"])
    assert not (split_sets["training"] & split_sets["test"])
    assert not (split_sets["validation"] & split_sets["test"])
    print(f"\nSaved master split list: {MASTER_SPLIT_CSV.relative_to(ROOT)} ({len(splits_df)} races, zero overlap).")


if __name__ == "__main__":
    main()
