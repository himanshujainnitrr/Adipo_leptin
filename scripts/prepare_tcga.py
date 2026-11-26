"""Create the three local analysis inputs from the cBioPortal breast PanCancer study."""

import argparse
import csv
import hashlib
import tarfile
import tempfile
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = "brca_tcga_pan_can_atlas_2018"
GENES = set("LEP LEPR ADIPOQ ADIPOR1 ADIPOR2 CD8A CD8B GZMA GZMB PRF1 "
            "PDCD1 LAG3 HAVCR2 TIGIT MKI67 PCNA IL6 TNF IFNG TGFB1".split())
TABLES = {
    "data_clinical_patient.txt": ("data_clinical_patient (2).txt",
        ["PATIENT_ID", "SEX", "AGE", "AJCC_PATHOLOGIC_TUMOR_STAGE", "SUBTYPE", "WEIGHT"]),
    "data_clinical_sample.txt": ("data_clinical_sample (1).txt",
        ["PATIENT_ID", "SAMPLE_ID", "SAMPLE_TYPE"]),
    "data_mrna_seq_v2_rsem.txt": ("data_mrna_seq_v2_rsem(1).txt", None),
}


def project(source, destination, columns):
    reader = csv.reader((line for line in source if not line.startswith("#")), delimiter="\t")
    header = next(reader)
    indices = [header.index(column) for column in columns] if columns else None
    if indices is None and header[:2] != ["Hugo_Symbol", "Entrez_Gene_Id"]:
        raise ValueError("Expected an RSEM expression matrix with Hugo_Symbol and Entrez_Gene_Id.")
    genes_found = set()
    with destination.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(columns or header)
        for row in reader:
            if not row:
                continue
            if indices is not None:
                writer.writerow([row[i] for i in indices])
            elif row[0] in GENES:
                if row[0] in genes_found or len(row) != len(header):
                    raise ValueError(f"Unexpected expression row for {row[0]}")
                writer.writerow(row)
                genes_found.add(row[0])
    if indices is None and genes_found != GENES:
        raise ValueError(f"Missing genes: {sorted(GENES - genes_found)}")


def prepare(source, output):
    output.mkdir(parents=True, exist_ok=True)
    with (ROOT / "data_manifest.csv").open(encoding="utf-8") as f:
        expected = {Path(row["file"]).name: row["sha256"] for row in csv.DictReader(f)}
    with tempfile.TemporaryDirectory(dir=output) as temporary, ExitStack() as resources:
        stage = Path(temporary)
        if source.is_dir():
            for name, (target, columns) in TABLES.items():
                with (source / name).open(encoding="utf-8-sig", newline="") as f:
                    project(f, stage / target, columns)
        else:
            archive = resources.enter_context(tarfile.open(source, "r|gz"))
            found = set()
            for member in archive:
                parts = Path(member.name).parts
                if not member.isfile() or not parts or parts[-1] not in TABLES:
                    continue
                if len(parts) > 1 and parts[-2] != STUDY:
                    continue
                name = parts[-1]
                if name in found:
                    raise ValueError(f"Duplicate archive entry for {name}")
                target, columns = TABLES[name]
                with archive.extractfile(member) as binary:
                    project((line.decode("utf-8-sig") for line in binary), stage / target, columns)
                found.add(name)
                if found == set(TABLES):
                    break
            if found != set(TABLES):
                raise ValueError(f"Missing study tables: {sorted(set(TABLES) - found)}")
        for target, _ in TABLES.values():
            built = stage / target
            sha = hashlib.sha256(built.read_bytes()).hexdigest()
            if sha != expected[target]:
                print(f"{target}: differs from manuscript bytes (SHA-256 {sha}). "
                      "Check the source release and compare the cohort QC and results.")
            else:
                print(f"{target}: matches manuscript SHA-256.")
            existing = output / target
            if existing.exists() and existing.read_bytes() != built.read_bytes():
                raise FileExistsError(f"Different local file already exists: {existing}")
        for target, _ in TABLES.values():
            if not (output / target).exists():
                (stage / target).replace(output / target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Study .tar.gz or extracted study directory")
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    prepare(args.source, args.output)
