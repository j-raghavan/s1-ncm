"""The provenance gate must pass: every source declared, licensed and permissively usable."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_provenance_gate_passes():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_lineage.py")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"provenance gate failed:\n{result.stdout}\n{result.stderr}"


def test_lineage_and_doc_in_sync():
    """Every named source in lineage.yaml is also mentioned in LINEAGE.md, so the two cannot drift."""
    import re

    yaml_text = (ROOT / "lineage.yaml").read_text()
    doc_text = (ROOT / "LINEAGE.md").read_text().lower()
    names = re.findall(r"^\s*- name:\s*(.+)$", yaml_text, flags=re.MULTILINE)
    assert names, "no named entries found in lineage.yaml"
    # Check the distinctive head word of each name appears in the prose.
    for name in names:
        head = name.strip().split()[0].lower()
        assert head in doc_text, f"lineage.yaml entry '{name}' is not reflected in LINEAGE.md"
