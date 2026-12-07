# Raw A40 validation evidence

These archives contain all 182 original files: worker JSON with complete
parameter/gradient checkpoints, worker logs, metadata, results JSONL and summary
JSON. No arrays or failures were removed. They are lossless repackages of the
original smoke and standard ZIPs, using solid compression to avoid storing
duplicate checkpoints repeatedly.

- [Smoke archive](ltn-cuda-smoke-1.tar.xz): 35 files.
- [Standard archive](ltn-cuda-standard-1.tar.xz): 147 files.
- [Manifest](manifest.json): published archive hashes, original ZIP hashes and
  each member's original byte count and SHA-256.

The original ZIP hashes differ from the published archive hashes because the
container format changed. Member contents match the originals exactly. The
recorded benchmark source is `40ad801`; the historical results intentionally
do not contain metadata fields added by subsequent review fixes.

From the repository root, this standard-library-only check verifies every
published byte and recomputes the numerical comparisons from complete raw
checkpoints. It does not require a framework or GPU:

```bash
python - <<'PY'
import hashlib
import json
from pathlib import Path
import tarfile

from benchmarks.accelerators import _comparisons

root = Path("reports/backend-cuda-2026-12-07/raw")
manifest = json.loads((root / "manifest.json").read_text())
for entry in manifest["archives"]:
    archive = root / entry["published_archive"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == entry["published_archive_sha256"]
    with tarfile.open(archive, "r:xz") as bundle:
        assert set(bundle.getnames()) == set(entry["files"])
        files = {}
        for member in bundle:
            data = bundle.extractfile(member).read()
            expected = entry["files"][member.name]
            assert len(data) == expected["bytes"]
            assert hashlib.sha256(data).hexdigest() == expected["sha256"]
            files[member.name] = data
    prefix = entry["original_zip"].removesuffix(".zip") + "/"
    records = [json.loads(line) for line in files[prefix + "results.jsonl"].splitlines()]
    saved = json.loads(files[prefix + "summary.json"])
    comparisons = _comparisons(records)
    assert comparisons == saved["comparisons"]
    passed = sum(row["status"] == "ok" for row in comparisons)
    print(f"{archive.name}: {len(records)} workers, {passed}/{len(comparisons)} comparisons passed")
PY
```

Expected output:

```text
ltn-cuda-smoke-1.tar.xz: 16 workers, 12/12 comparisons passed
ltn-cuda-standard-1.tar.xz: 72 workers, 70/72 comparisons passed
```

The two standard failures remain visible. See the
[report](../../backend-cuda-validation.md) for the float64 reference and native
TensorFlow diagnosis. Passing the artifact-integrity check does not change the
standard run's `needs_review` status.
