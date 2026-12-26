# -*- coding: utf-8 -*-
"""Broad inventory of the project: directories, files, sizes, extensions."""
import os, json, collections

ROOT = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT"
SKIP_DIRS = {".git", "__pycache__", ".ipynb_checkpoints"}

def human(n):
    for u in ["B", "Ko", "Mo", "Go", "To"]:
        if n < 1024:
            return f"{n:.3f} {u}" if u != "B" else f"{n} B"
        n /= 1024
    return f"{n:.3f} Po"

def walk_stats(top):
    stats = {"files": 0, "bytes": 0, "ext": collections.Counter(),
             "dirs": 0, "dir_list": []}
    for dirpath, dirnames, filenames in os.walk(top):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        stats["dirs"] += len(dirnames)
        rel = os.path.relpath(dirpath, ROOT)
        stats["dir_list"].append(rel)
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(p)
            except OSError:
                continue
            stats["files"] += 1
            stats["bytes"] += sz
            ext = os.path.splitext(fn)[1].lower() or "(none)"
            stats["ext"][ext] += 1
    return stats

out = {}
for top in sorted(os.listdir(ROOT)):
    p = os.path.join(ROOT, top)
    if os.path.isdir(p) and top not in SKIP_DIRS:
        s = walk_stats(p)
        out[top] = {
            "files": s["files"], "bytes": s["bytes"], "human": human(s["bytes"]),
            "dirs": s["dirs"],
            "ext": dict(s["ext"].most_common()),
        }
    elif os.path.isfile(p):
        sz = os.path.getsize(p)
        out[top] = {"files": 1, "bytes": sz, "human": human(sz), "dirs": 0,
                    "ext": {os.path.splitext(top)[1].lower() or "(none)": 1}}

print(json.dumps(out, ensure_ascii=False, indent=2))

# Full directory tree of DATASETS with per-dir file counts/bytes
print("\n===== DATASETS TREE =====")
for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, "DATASETS")):
    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
    rel = os.path.relpath(dirpath, ROOT)
    tot = 0
    for fn in filenames:
        try: tot += os.path.getsize(os.path.join(dirpath, fn))
        except OSError: pass
    print(f"{rel} | files={len(filenames)} | {human(tot)}")
