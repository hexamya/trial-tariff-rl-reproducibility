"""Regenerate all manuscript exhibits from the two extracted archives."""
from pathlib import Path
import hashlib
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    if not (root / "ARCHIVED-RESULTS.sha256").is_file():
        raise SystemExit("Extract the archived-results ZIP into the source directory first.")
    for line in (root / "ARCHIVED-RESULTS.sha256").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Input checksum mismatch for {name}")
    for script in ("report_tariff_economics", "export_tariff_tables", "ee_secondary_tables",
                   "report_ee_frequency", "report_calendar_checks", "report_mechanism"):
        subprocess.run([sys.executable, "-X", "utf8", f"scripts/{script}.py"], cwd=root, check=True)
    lines = (root / "expected_tables.sha256").read_text(encoding="utf8").splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Unexpected table file {name}. Check package versions and line endings.")
    for key in [*range(1, 8), "S1"]:
        for ext in ("png", "pdf"):
            path = root / "outputs" / "ee_revised" / f"Figure_{key}.{ext}"
            if not path.stat().st_size:
                raise SystemExit(f"Empty artwork file {path.name}")
    print(f"Verified {len(lines)} table checksums and generated eight figures in two formats.")


if __name__ == "__main__":
    main()
