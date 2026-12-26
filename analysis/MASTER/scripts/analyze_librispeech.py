# -*- coding: utf-8 -*-
"""Measured LibriSpeech audit: FLAC counts, exact durations from STREAMINFO, transcripts."""
import os, tarfile, json, collections, struct, re

BASE = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS\Speech\LibriSpeech"

def flac_info(raw):
    if raw[:4] != b"fLaC":
        return None
    # first metadata block header
    if len(raw) < 42:
        return None
    header = raw[4:8]
    length = (header[1] << 16) | (header[2] << 8) | header[3]
    if (header[0] & 0x7F) != 0:  # not STREAMINFO
        return None
    b = raw[8:8+length]
    if len(b) < 18:
        return None
    sr = (b[10] << 12) | (b[11] << 4) | (b[12] >> 4)
    total = ((b[13] & 0x0F) << 32) | (b[14] << 24) | (b[15] << 16) | (b[16] << 8) | b[17]
    ch = ((b[12] >> 1) & 0x07) + 1
    bits = (((b[12] & 0x01) << 4) | (b[13] >> 4)) + 1
    return {"sample_rate": sr, "total_samples": total, "channels": ch, "bits": bits}

out = {}
for fn in sorted(os.listdir(BASE)):
    if not fn.endswith(".tar.gz"): continue
    p = os.path.join(BASE, fn)
    n_flac = 0
    n_other = 0
    total_samples = 0
    sample_rates = collections.Counter()
    bits = collections.Counter()
    channels = collections.Counter()
    trans_lines = 0
    trans_files = 0
    flac_ids = set()
    trans_ids = set()
    speakers = set()
    with tarfile.open(p, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = m.name
            if name.lower().endswith(".flac"):
                n_flac += 1
                flac_ids.add(os.path.splitext(os.path.basename(name))[0])
                parts = name.split("/")
                if len(parts) >= 4:
                    speakers.add(parts[-3])
                f = tf.extractfile(m)
                raw = f.read(64)
                info = flac_info(raw)
                if info:
                    total_samples += info["total_samples"]
                    sample_rates[info["sample_rate"]] += 1
                    bits[info["bits"]] += 1
                    channels[info["channels"]] += 1
            elif name.lower().endswith(".txt") and "trans" in os.path.basename(name).lower():
                trans_files += 1
                data = tf.extractfile(m).read().decode("utf-8", errors="replace")
                lines = [l for l in data.splitlines() if l.strip()]
                trans_lines += len(lines)
                for l in lines:
                    trans_ids.add(l.split(" ", 1)[0])
            else:
                n_other += 1
    # sample rate may be 16000
    sr = sample_rates.most_common(1)[0][0] if sample_rates else None
    hours = total_samples / sr / 3600 if sr else None
    out[fn] = {
        "flac_files": n_flac, "other_files": n_other,
        "speakers": len(speakers),
        "total_samples": total_samples, "sample_rate": sr,
        "hours": round(hours, 3) if hours else None,
        "sample_rates": dict(sample_rates), "bits": dict(bits), "channels": dict(channels),
        "transcript_files": trans_files, "transcript_lines": trans_lines,
        "flac_ids": len(flac_ids), "transcript_ids": len(trans_ids),
        "transcript_coverage_pct": round(100 * len(flac_ids & trans_ids) / max(1, len(flac_ids)), 2),
    }
    print(fn, out[fn], flush=True)

with open(r"ANALYSIS/MASTER/output/librispeech_stats.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1))
