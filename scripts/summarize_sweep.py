#!/usr/bin/env python3
"""Summarize the Muon deep-dive sweep for review. Reads the orchestrator state
(runs/orchestrator/) + live `gpu status`; prints progress, a grouped results table,
and failures. Cheap to run — used by periodic check-ins and by the human on return.

Usage: python scripts/summarize_sweep.py [--md]   (--md = markdown table for the doc)
"""
import csv, json, os, subprocess, sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(REPO, "runs", "orchestrator")
BACKLOG = os.path.join(REPO, "bench", "rail", "sweep_backlog.txt")


def load_results():
    p = os.path.join(S, "results.csv")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def gpu_status():
    try:
        out = subprocess.run(["gpu", "status"], capture_output=True, text=True, timeout=30).stdout
        return {j["name"]: j["status"] for j in json.loads(out)}
    except Exception:
        return {}


def backlog_bases():
    if not os.path.exists(BACKLOG):
        return []
    out = []
    for line in open(BACKLOG):
        line = line.strip()
        if line:
            out.append(os.path.basename(line)[:-5])  # strip .yaml
    return out


def submitted_map():
    p = os.path.join(S, "submitted.tsv")
    m = {}
    if os.path.exists(p):
        for line in open(p):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                m[parts[0]] = parts[1]  # logical -> jobname
    return m


def main():
    md = "--md" in sys.argv
    results = {r["name"]: r for r in load_results()}
    st = gpu_status()
    sub = submitted_map()
    bases = backlog_bases()

    done = [b for b in bases if b in results]
    sub_live = [b for b in bases if b in sub and b not in results]
    todo = [b for b in bases if b not in sub and b not in results]

    print(f"# Muon deep-dive sweep — progress")
    print(f"backlog={len(bases)}  harvested={len(done)}  live/submitted={len(sub_live)}  not-yet-submitted={len(todo)}")
    live = {n: s for n, s in st.items() if s in ("running", "pending", "queued")}
    print(f"live on rail now: " + (", ".join(f"{n}[{s}]" for n, s in live.items()) or "(none)"))
    print()

    # group results by experiment family (strip -sN seed suffix)
    fam = defaultdict(list)
    for name, r in results.items():
        base = name.rsplit("-s", 1)[0]
        fam[base].append(r)

    hdr = ["experiment", "seeds", "final_CE (mean±sd)", "hellaswag", "status"]
    rows = []
    for base in sorted(fam):
        rs = fam[base]
        ces = [float(r["final_ce"]) for r in rs if r["final_ce"] not in ("NA", "")]
        hss = [float(r["hellaswag_lnacc"]) for r in rs if r["hellaswag_lnacc"] not in ("NA", "")]
        n = len(ces)
        if n:
            mean = sum(ces) / n
            sd = (sum((c - mean) ** 2 for c in ces) / n) ** 0.5 if n > 1 else 0.0
            ce_s = f"{mean:.3f}±{sd:.3f}" if n > 1 else f"{mean:.3f}"
        else:
            ce_s = "NA"
        hs_s = f"{sum(hss)/len(hss):.3f}" if hss else "NA"
        oks = sum(1 for r in rs if r["status"] == "succeeded")
        rows.append([base, f"{oks}/{len(rs)}", ce_s, hs_s, "ok" if oks == len(rs) else "PARTIAL/FAIL"])

    if md:
        print("| " + " | ".join(hdr) + " |")
        print("|" + "|".join("---" for _ in hdr) + "|")
        for r in rows:
            print("| " + " | ".join(r) + " |")
    else:
        w = [max(len(str(x)) for x in [hdr[i]] + [r[i] for r in rows]) for i in range(len(hdr))]
        print("  ".join(hdr[i].ljust(w[i]) for i in range(len(hdr))))
        for r in rows:
            print("  ".join(str(r[i]).ljust(w[i]) for i in range(len(hdr))))

    fails = [r for r in results.values() if r["status"] != "succeeded"]
    if fails:
        print(f"\nFAILURES ({len(fails)}):")
        for r in fails:
            print(f"  {r['name']}: status={r['status']} step={r['final_step']}/{r['max_step']}")


if __name__ == "__main__":
    main()
