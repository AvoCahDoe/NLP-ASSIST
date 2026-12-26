# -*- coding: utf-8 -*-
"""Inspect DVOICE CSV contents and a WAV header without extracting the archive."""
import os, tarfile, io, csv, json, collections

T = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS\Speech\DVOICE v2.0 Darija\v2.0.darija.tar.gz"

with tarfile.open(T, "r:gz") as tf:
    members = tf.getmembers()
    csvs = [m for m in members if m.name.lower().endswith(".csv")]
    wavs = [m for m in members if m.name.lower().endswith(".wav")]
    print("CSV count", len(csvs), "WAV count", len(wavs))
    for m in csvs:
        print("=" * 70)
        print(m.name, m.size)
        data = tf.extractfile(m).read().decode("utf-8", errors="replace")
        print(data[:2000])
        print("lines:", data.count("\n"))
    # inspect one wav header
    print("=" * 70)
    print("WAV sample header")
    m = wavs[0]
    raw = tf.extractfile(m).read(256)
    print(m.name, m.size, raw[:64])
    # parse RIFF
    if raw[:4] == b"RIFF":
        import struct
        print("riff size", struct.unpack("<I", raw[4:8])[0])
        print("fmt", raw[8:12], "chunk size", struct.unpack("<I", raw[16:20])[0])
        print("audio format", struct.unpack("<H", raw[20:22])[0], "channels", struct.unpack("<H", raw[22:24])[0])
        print("sample rate", struct.unpack("<I", raw[24:28])[0], "byte rate", struct.unpack("<I", raw[28:32])[0])
        print("bits", struct.unpack("<H", raw[34:36])[0])
    # top-level structure
    tops = collections.Counter(m.name.split("/")[0] for m in members)
    print("top-level:", tops)
    print("sample names:", [m.name for m in members[:20]])
