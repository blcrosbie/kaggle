"""Write submissions/submission_<score>.csv from the best store and (optionally) submit it to Kaggle.

  python src/submit.py                 # write + validate only
  python src/submit.py --go -m "v2 cpp seed sweep"
Skips the upload if the score is not better than the last one we submitted (unless --force).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone

from calc import ROOT, load_best, write_submission
from osenv import kaggle_cmd

SUBDIR = ROOT / "submissions"
LOG = SUBDIR / "submitted.jsonl"


def last_submitted() -> int | None:
    if not LOG.exists():
        return None
    rows = [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    return min(r["score"] for r in rows) if rows else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="actually upload to Kaggle")
    ap.add_argument("-m", "--message", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    best = load_best("scored")
    fn = SUBDIR / "submission.csv"
    s = write_submission(best, fn)
    print(f"wrote {fn}  score={s}")
    prev = last_submitted()
    if not a.go:
        print(f"(dry run; best submitted so far: {prev})")
        return
    if prev is not None and s >= prev and not a.force:
        print(f"not better than last submitted {prev}; skipping upload")
        return
    msg = f"{s} {a.message}".strip()
    r = subprocess.run([*kaggle_cmd(), "competitions", "submit", "-c", "santa-2026", "-f", str(fn), "-m", msg], capture_output=True, text=True)
    print(r.stdout, r.stderr)
    if r.returncode == 0:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"score": s, "message": msg, "utc": datetime.now(timezone.utc).isoformat()}) + "\n")


if __name__ == "__main__":
    main()
