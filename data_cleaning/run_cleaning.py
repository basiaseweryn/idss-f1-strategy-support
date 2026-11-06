"""Run the small missing-value and DNF steps over downloaded race CSVs."""

from pathlib import Path
from tempfile import TemporaryDirectory

from data_cleaning.dnf import remove_dnf
from data_cleaning.missing_values import clean_missing_values


def clean_seasons(start_year=2000, end_year=2025, project_root=None):
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    raw_root = root / "dataset" / "raw"
    clean_root = root / "dataset"
    cleaned_files = 0

    for season in range(start_year, end_year + 1):
        for source in sorted((raw_root / str(season)).glob("*.csv")):
            target = clean_root / str(season) / source.name
            with TemporaryDirectory() as temporary_directory:
                intermediate = Path(temporary_directory) / source.name
                clean_missing_values(source, intermediate)
                remove_dnf(intermediate, target)
            cleaned_files += 1
    return cleaned_files