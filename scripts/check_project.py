"""Project health check for the DiCo-NLI course project (standard library only).

Run from anywhere inside the repo:
    python scripts/check_project.py
    python scripts/check_project.py --no-fetch      # skip contacting GitHub

It reports PASS / WARN / TODO for: git sync with GitHub, repo structure,
pinned environment, saved results, submission ZIP format, accidental secrets,
and the course requirements that are still open. Paste the output to your
assistant to verify progress.
"""
import argparse
import csv
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

LABELS = {"EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"}
results = []  # (status, message)


def add(status, msg):
    results.append((status, msg))
    print(f"[{status:<4}] {msg}")


def git(root, *args):
    try:
        p = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except FileNotFoundError:
        return 127, "", "git not found"


def find_root():
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        if (p / ".git").exists():
            return p
    return here.parent


def check_git(root, fetch):
    print("\n== Git / GitHub ==")
    rc, out, _ = git(root, "rev-parse", "--is-inside-work-tree")
    if rc != 0:
        add("FAIL", "not inside a git repository")
        return
    rc, url, _ = git(root, "remote", "get-url", "origin")
    add("PASS" if rc == 0 else "FAIL", f"remote origin: {url or 'NOT SET'}")
    if fetch and rc == 0:
        frc, _, ferr = git(root, "fetch", "origin")
        if frc != 0:
            add("WARN", f"git fetch failed (offline or no access): {ferr[:80]}")
    _, branch, _ = git(root, "rev-parse", "--abbrev-ref", "HEAD")
    add("PASS" if branch == "main" else "WARN", f"current branch: {branch}")
    _, status, _ = git(root, "status", "--porcelain")
    if status:
        n = len(status.splitlines())
        add("FAIL", f"{n} uncommitted change(s) -> run: git add . ; git commit -m \"...\"")
        for line in status.splitlines()[:8]:
            print("        " + line)
    else:
        add("PASS", "working tree clean (nothing uncommitted)")
    rc, counts, _ = git(root, "rev-list", "--left-right", "--count", "HEAD...origin/main")
    if rc == 0 and counts:
        ahead, behind = counts.split()
        if ahead == "0" and behind == "0":
            add("PASS", "local main == origin/main (fully pushed and up to date)")
        else:
            if ahead != "0":
                add("FAIL", f"{ahead} commit(s) not pushed -> run: git push")
            if behind != "0":
                add("WARN", f"{behind} commit(s) on GitHub not pulled -> run: git pull --rebase")
    else:
        add("WARN", "cannot compare with origin/main (no upstream or never fetched)")
    _, last, _ = git(root, "log", "-1", "--format=%h %s")
    add("INFO", f"last commit: {last}")


def check_structure(root):
    print("\n== Repository structure ==")
    must = ["README.md", "requirements.txt", ".gitignore", "src", "scripts", "results",
            "third_party/starter_kit"]
    for m in must:
        p = root / m
        if p.exists():
            add("PASS", f"{m} present")
        else:
            tag = "TODO" if m == "README.md" else "WARN"
            add(tag, f"{m} missing")
    for m in ["configs", "submissions", "results/RESULTS.md"]:
        add("PASS" if (root / m).exists() else "WARN", f"{m} {'present' if (root / m).exists() else 'missing'}")
    cfgs = list((root / "configs").glob("*.y*ml")) if (root / "configs").exists() else []
    add("PASS" if cfgs else "TODO", f"{len(cfgs)} experiment config file(s) in configs/ (fixed seeds live here)")


def check_env(root):
    print("\n== Pinned environment ==")
    req = root / "requirements.txt"
    if not req.exists():
        add("FAIL", "requirements.txt missing")
        return
    txt = req.read_text(encoding="utf-16" if req.read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8",
                        errors="ignore").lower()
    for pkg in ["torch", "transformers", "numpy", "pandas", "scikit-learn"]:
        m = re.search(rf"^{re.escape(pkg)}==([^\s]+)", txt, re.M)
        add("PASS" if m else "WARN", f"{pkg} pinned: {m.group(1) if m else 'NOT PINNED'}")
    if "\x00" in req.read_text(errors="ignore"):
        add("WARN", "requirements.txt is UTF-16 (PowerShell redirect); pip may fail -> re-create with: pip freeze | Out-File -Encoding ascii requirements.txt")
    add("INFO", f"python running this check: {sys.version.split()[0]} (project uses 3.12)")


def check_results(root):
    print("\n== Saved results (official scorer outputs) ==")
    files = sorted((root / "results").rglob("scores.json")) if (root / "results").exists() else []
    if not files:
        add("WARN", "no scores.json files found under results/")
        return
    print(f"        {'run':<58}{'wF1':>7}{'Soft':>7}{'Hard':>7}")
    for f in files:
        try:
            d = json.loads(f.read_text())
            name = str(f.parent.relative_to(root / "results"))[:57]
            print(f"        {name:<58}{d['weighted_f1']:>7.3f}{d['soft_cons']:>7.3f}{d['hard_cons']:>7.3f}")
        except Exception as e:  # noqa: BLE001
            add("WARN", f"could not read {f}: {e}")
    add("PASS", f"{len(files)} scored run(s) saved")
    import re as _re
    from pathlib import Path as _P
    _res = _P(__file__).resolve().parent.parent / "results"
    _runs = {}
    for _d in _res.glob("dev_track1_*_seed*_scores"):
        _m = _re.match(r"dev_track1_(.+)_seed(\d+)_scores$", _d.name)
        if _m and (_d / "scores.json").exists():
            _runs.setdefault(_m.group(1), []).append(_m.group(2))
    _ok = {k: v for k, v in _runs.items() if len(v) >= 3}
    if len(_ok) >= 3:
        add("PASS", f"multi-seed results: {len(_ok)} variants with >=3 scored seeds each ({', '.join(sorted(_ok))})")
    else:
        add("TODO", f"multi-seed results: only {len(_ok)} variant(s) with >=3 scored seeds (need 3 variants)")


def check_submissions(root):
    print("\n== Submission ZIPs ==")
    zips = sorted((root / "submissions").glob("*.zip")) if (root / "submissions").exists() else []
    if not zips:
        add("TODO", "no submission ZIP yet in submissions/ (do a dev-phase format test early)")
        return
    for z in zips:
        try:
            zf = zipfile.ZipFile(z)
            names = zf.namelist()
            ok_names = set(names) <= {"track1_predictions.csv", "description.txt"} and "track1_predictions.csv" in names
            add("PASS" if ok_names else "FAIL", f"{z.name}: files at root = {names}")
            rows = list(csv.reader(io.TextIOWrapper(zf.open("track1_predictions.csv"), encoding="utf-8")))
            hdr_ok = rows[0] == ["instance_id", "label"]
            ids = [r[0] for r in rows[1:]]
            bad = {r[1] for r in rows[1:]} - LABELS
            add("PASS" if hdr_ok else "FAIL", f"{z.name}: header {rows[0]}")
            add("PASS" if len(ids) == len(set(ids)) else "FAIL", f"{z.name}: {len(ids)} rows, duplicates={len(ids) - len(set(ids))}")
            add("PASS" if not bad else "FAIL", f"{z.name}: invalid labels = {sorted(bad) or 'none'}")
            if "description.txt" not in names:
                add("INFO", f"{z.name}: no description.txt (fine for dev phase, REQUIRED for final phase)")
        except Exception as e:  # noqa: BLE001
            add("FAIL", f"{z.name}: {e}")


def check_secrets(root):
    print("\n== Accidental secrets / junk in git ==")
    rc, files, _ = git(root, "ls-files")
    tracked = files.splitlines() if rc == 0 else []
    pat = re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")
    hits = []
    for f in tracked:
        p = root / f
        if p.suffix.lower() in {".py", ".md", ".txt", ".yml", ".yaml", ".json", ".ipynb", ".sh", ".cfg"} and p.exists():
            try:
                if pat.search(p.read_text(errors="ignore")):
                    hits.append(f)
            except OSError:
                pass
    add("PASS" if not hits else "FAIL", f"GitHub tokens in tracked files: {hits or 'none'}")
    big = [f for f in tracked if (root / f).exists() and (root / f).stat().st_size > 20 * 1024 * 1024]
    add("PASS" if not big else "WARN", f"files > 20 MB tracked: {big or 'none'}")
    ipynb = [f for f in tracked if f.endswith(".ipynb")]
    add("INFO" if not ipynb else "WARN", f"notebooks tracked: {ipynb or 'none'} (clear outputs before committing: tokens can hide there)")


def check_requirements_doc(root):
    print("\n== Instructor requirements still to cover in README ==")
    readme = root / "README.md"
    text = readme.read_text(errors="ignore").lower() if readme.exists() else ""
    items = {
        "reproduction instructions (setup + run commands)": ["reproduc"],
        "fixed seeds documented": ["seed"],
        "AI-assistant use declared": ["ai assistant", "claude", "ai-assist", "ai tool"],
        "contribution table per member": ["contribution"],
        "external models/data cited (organizers' starter kit, HF models)": ["starter kit", "hugging face", "huggingface"],
        "Codabench team/organization name + registration proof noted": ["codabench"],
    }
    for label, keys in items.items():
        found = any(k in text for k in keys)
        add("PASS" if found else "TODO", label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    root = find_root()
    print(f"Project root: {root}")
    check_git(root, fetch=not args.no_fetch)
    check_structure(root)
    check_env(root)
    check_results(root)
    check_submissions(root)
    check_secrets(root)
    check_requirements_doc(root)
    counts = {}
    for s, _ in results:
        counts[s] = counts.get(s, 0) + 1
    print("\n== Summary ==")
    print("  " + "   ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    print("  FAIL = fix now, WARN = check, TODO = still open for the course requirements.")
    sys.exit(1 if counts.get("FAIL") else 0)


if __name__ == "__main__":
    main()
