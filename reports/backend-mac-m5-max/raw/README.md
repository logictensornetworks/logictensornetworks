# Raw Apple M5 Max validation evidence

These archives contain all 182 original files from the uploaded Mac rerun:
worker JSON with complete parameter/gradient checkpoints, worker logs, metadata,
results JSONL and summary JSON. No arrays or failures were removed. They are
lossless repackages of the original smoke and standard ZIPs, using solid
compression to avoid storing duplicate checkpoints repeatedly.

- [Smoke archive](ltn-mac-smoke-2.tar.xz): 35 files, 16 workers, 12 numerical
  comparisons and 20 behavior probes.
- [Standard archive](ltn-mac-standard-2.tar.xz): 147 files, 72 workers and 72
  numerical comparisons.
- [Manifest](manifest.json): published archive hashes, original ZIP hashes and
  each member's original byte count and SHA-256.

All workers, numerical comparisons and behavior probes passed. The recorded
clean benchmark revision is `87cb52f6c6101c51c6af76690a9d452184d00578`;
both bundles' five benchmark source hashes were verified against that commit.
These are historical measurements, not results from a later runner revision.
TensorFlow uses explicitly mixed CPU/Metal placement; Torch MPS fallback is
disabled. See the [report](../../backend-mac-validation.md) for measurements,
source provenance and interpretation limits.

The original ZIP hashes differ from the published archive hashes because the
container format changed. All member contents match the originals exactly.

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

root = Path("reports/backend-mac-m5-max/raw")
manifest = json.loads((root / "manifest.json").read_text())
for entry in manifest["archives"]:
    archive = root / entry["published_archive"]
    assert archive.stat().st_size == entry["published_archive_bytes"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == entry["published_archive_sha256"]
    with tarfile.open(archive, "r:xz") as bundle:
        assert len(bundle.getmembers()) == len(entry["files"])
        assert set(bundle.getnames()) == set(entry["files"])
        files = {}
        for member in bundle:
            assert member.isfile()
            data = bundle.extractfile(member).read()
            expected = entry["files"][member.name]
            assert len(data) == expected["bytes"]
            assert hashlib.sha256(data).hexdigest() == expected["sha256"]
            files[member.name] = data
    prefix = entry["original_zip"].removesuffix(".zip") + "/"
    metadata = json.loads(files[prefix + "metadata.json"])
    assert metadata["source_sha"] == manifest["measured_source_sha"]
    assert metadata["source_dirty"] is False
    records = [json.loads(line) for line in files[prefix + "results.jsonl"].splitlines()]
    saved = json.loads(files[prefix + "summary.json"])
    comparisons = _comparisons(records)
    assert comparisons == saved["comparisons"]
    assert saved["status"] == "ok"
    assert len(records) == entry["worker_count"]
    assert len(comparisons) == entry["comparison_count"]
    assert all(row["status"] == "ok" for row in records + comparisons)
    probes = [probe for row in records if row["case"]["kind"] == "checks" for probe in row["checks"]]
    assert len(probes) == entry["behavior_probe_count"]
    assert all(probe["status"] == "ok" for probe in probes)
    print(f"{archive.name}: {len(records)} workers, {len(comparisons)} comparisons, {len(probes)} probes; all passed")
PY
```

Expected output:

```text
ltn-mac-smoke-2.tar.xz: 16 workers, 12 comparisons, 20 probes; all passed
ltn-mac-standard-2.tar.xz: 72 workers, 72 comparisons, 0 probes; all passed
```

The smoke probes include the original Torch MPS regression: CPU `$true` and
`$false` literal tensors combined with MPS predicate results. Both passed on the
actual Mac. The standard profile measures training workloads; it does not repeat
the dedicated smoke probes.
