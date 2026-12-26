# -*- coding: utf-8 -*-
"""Measured DVOICE v2.0 Darija audit: CSVs, WAV durations, augmentation, leakage."""
import os, tarfile, csv, io, json, re, collections, statistics, struct

T = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS\Speech\DVOICE v2.0 Darija\v2.0.darija.tar.gz"
AUG_PREFIXES = ["frequency_dropout", "speed_perturbation", "time_dropout", "augmentation_lobe", "clipping"]

def base_id(name):
    b = os.path.basename(name)
    if b.endswith(".wav"): b = b[:-4]
    if "-" in b:
        pref = b.split("-", 1)[0]
        if pref in AUG_PREFIXES:
            return b.split("-", 1)[1]
    return b

def parse_wav_duration(raw):
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None, None
    pos = 12
    byte_rate = None
    data_size = None
    while pos + 8 <= len(raw):
        cid = raw[pos:pos+4]
        size = struct.unpack("<I", raw[pos+4:pos+8])[0]
        if cid == b"fmt ":
            fmt = raw[pos+8:pos+8+size]
            if len(fmt) >= 16:
                byte_rate = struct.unpack("<I", fmt[8:12])[0]
        elif cid == b"data":
            data_size = size
            break
        pos += 8 + size + (size % 2)
    if byte_rate and data_size is not None:
        return data_size / byte_rate, byte_rate
    return None, byte_rate

out = {"splits": {}, "files_not_in_csv": 0}
rows_by_split = {}
with tarfile.open(T, "r:gz") as tf:
    members = tf.getmembers()
    wavs = [m for m in members if m.name.lower().endswith(".wav")]
    csvs = {os.path.basename(m.name)[:-4]: m for m in members if m.name.lower().endswith(".csv")}
    out["n_wav"] = len(wavs)
    out["n_csv"] = len(csvs)
    referenced = set()
    all_words = []
    all_durations = []
    for split, m in sorted(csvs.items()):
        data = tf.extractfile(m).read().decode("utf-8-sig", errors="replace")
        rd = [{ (k.lstrip("\ufeff") if k else k): v for k, v in row.items() } for row in csv.DictReader(io.StringIO(data), delimiter="\t")]
        words = [r["words"] for r in rd if r.get("words")]
        durs = [float(r["duration"]) for r in rd if r.get("duration")]
        names = [r["wav"] for r in rd]
        pref = collections.Counter()
        for n in names:
            b = os.path.basename(n)
            p = b.split("-", 1)[0] if "-" in b else "original"
            pref[p if p in AUG_PREFIXES else "original"] += 1
        rows_by_split[split] = rd
        referenced.update(os.path.basename(n) for n in names)
        all_words.extend(words); all_durations.extend(durs)
        out["splits"][split] = {
            "rows": len(rd), "unique_wav_names": len(set(names)),
            "total_declared_seconds": round(sum(durs), 2),
            "total_declared_hours": round(sum(durs)/3600, 3),
            "mean_declared_seconds": round(statistics.mean(durs), 3) if durs else None,
            "empty_words": sum(1 for w in words if not w.strip()),
            "duplicate_words": len(words) - len(set(words)),
            "prefix_counts": dict(pref),
            "script_arabic_chars": sum(len(re.findall(r"[\u0600-\u06FF]", w)) for w in words),
            "sample": words[:3],
        }
    out["csv_total_rows"] = sum(len(v) for v in rows_by_split.values())
    out["csv_total_declared_hours"] = round(sum(all_durations)/3600, 3)
    out["all_words"] = len(all_words)
    out["unique_words"] = len(set(all_words))
    out["duplicate_words_all"] = len(all_words) - len(set(all_words))

    # base-id leakage across splits
    split_bases = {s: set(base_id(r["wav"]) for r in rd) for s, rd in rows_by_split.items()}
    leak = {}
    ks = list(split_bases)
    for i in range(len(ks)):
        for j in range(i+1, len(ks)):
            leak[f"{ks[i]}__{ks[j]}"] = len(split_bases[ks[i]] & split_bases[ks[j]])
    out["base_id_overlap_across_splits"] = leak
    out["unique_base_ids"] = len(set().union(*split_bases.values()))

    # WAV durations from headers
    total_sec = 0.0
    n_ok = n_bad = 0
    by_prefix_dur = collections.defaultdict(float)
    by_prefix_count = collections.Counter()
    missing = []
    for m in wavs:
        raw = tf.extractfile(m).read(128)
        dur, br = parse_wav_duration(raw)
        b = os.path.basename(m.name)
        p = b.split("-", 1)[0] if "-" in b else "original"
        p = p if p in AUG_PREFIXES else "original"
        by_prefix_count[p] += 1
        if dur is None:
            n_bad += 1
            continue
        n_ok += 1
        total_sec += dur
        by_prefix_dur[p] += dur
        if b not in referenced:
            missing.append(b)
    out["wav_header_parsed"] = n_ok
    out["wav_header_failed"] = n_bad
    out["wav_total_seconds"] = round(total_sec, 2)
    out["wav_total_hours"] = round(total_sec/3600, 3)
    out["prefix_counts_all_wav"] = dict(by_prefix_count)
    out["prefix_hours_all_wav"] = {k: round(v/3600, 3) for k, v in by_prefix_dur.items()}
    out["n_wav_not_referenced_in_csv"] = len(set(missing))
    out["sample_unreferenced"] = missing[:10]
    out["sample_rate_hz"] = 16000
    out["channels"] = 1
    out["bits"] = 16

with open(r"ANALYSIS/MASTER/output/dvoice_stats.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1))
