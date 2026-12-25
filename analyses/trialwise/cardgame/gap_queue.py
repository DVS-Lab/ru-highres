"""Check the detached spatial replays before loading any estimates."""

import sys
import time
import subprocess
from concurrent.futures import ProcessPoolExecutor
from verify import verify
from padded_qc import verify_padding
from stage import write_json
from gap_stage import paths, cohort
from prepare import js
from manuscript_stats import tsv
from feedback import check


def ready(pair):
    name, s = pair
    o, *_ = paths()
    job = o / "jobs" / s
    deadline = time.monotonic() + 7200
    while not (o / (name + ".exit")).is_file():
        check(time.monotonic() < deadline, "Timed out waiting for spatial run")
        time.sleep(15)
    check((o / (name + ".exit")).read_text().strip() == "0", "Review preprocessing")
    a = js(job / "spatial-only.json")
    for i, idx in enumerate(a["indices"], 1):
        check(
            idx == tsv(o / "raw" / str(i) / "frames.tsv").frame.tolist(),
            "Original indices changed",
        )
    verify_padding(job, tasks=("card",))
    result = verify(job, guessing=True, spatial_only=True)
    write_json(job / "spatial_qc.json", result)
    print("Spatial checks passed", name, flush=True)


if __name__ == "__main__":
    o, *_ = paths()
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                ready, zip(["target", "replay1", "replay2"], cohort(), strict=True)
            )
        )
    for script in ["gap_estimate.py", "gap_compare.py"]:
        subprocess.run(
            [sys.executable, "-Bu", str(o / "src" / script), "spatial"], check=True
        )
