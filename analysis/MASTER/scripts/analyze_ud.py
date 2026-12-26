# -*- coding: utf-8 -*-
"""Real, measured audit of the three UD treebanks, read directly from ZIPs.

Handles CoNLL-U correctly:
- '#' comment lines ignored for token counts
- 'N-M' multiword-token ranges counted separately, never as tokens
- 'N.M' empty nodes counted separately, never as tokens
- only integer-ID lines are ordinary tokens
"""
import os, re, json, zipfile, hashlib, statistics, collections

ROOT = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT"
DS = os.path.join(ROOT, "DATASETS")

TASKS = {
    "Arabic-PADT": {
        "zip": os.path.join(DS, "POS Tagging", "Arabic — UD Arabic-PADT", "UD_Arabic-PADT-master.zip"),
        "prefix": "UD_Arabic-PADT-master",
        "files": {"train": "ar_padt-ud-train.conllu", "dev": "ar_padt-ud-dev.conllu", "test": "ar_padt-ud-test.conllu"},
        "lang": "ar",
    },
    "English-EWT": {
        "zip": os.path.join(DS, "POS Tagging", "English — UD English-EWT", "UD_English-EWT-master.zip"),
        "prefix": "UD_English-EWT-master",
        "files": {"train": "en_ewt-ud-train.conllu", "dev": "en_ewt-ud-dev.conllu", "test": "en_ewt-ud-test.conllu"},
        "lang": "en",
    },
    "French-GSD": {
        "zip": os.path.join(DS, "POS Tagging", "Français — UD French-GSD", "UD_French-GSD-master.zip"),
        "prefix": "UD_French-GSD-master",
        "files": {"train": "fr_gsd-ud-train.conllu", "dev": "fr_gsd-ud-dev.conllu", "test": "fr_gsd-ud-test.conllu"},
        "lang": "fr",
    },
}

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")  # harakat + tatweel

def parse_conllu(text, split):
    sentences = []
    cur = []
    n_mwt = 0
    n_empty = 0
    n_comments = 0
    malformed = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip("\n")
        if not line.strip():
            if cur:
                sentences.append(cur)
                cur = []
            continue
        if line.startswith("#"):
            n_comments += 1
            continue
        cols = line.split("\t")
        if len(cols) != 10:
            malformed.append({"line": lineno, "ncols": len(cols), "text": line[:120]})
            continue
        tid = cols[0]
        if re.fullmatch(r"\d+-\d+", tid):
            n_mwt += 1
            continue
        if re.fullmatch(r"\d+\.\d+", tid):
            n_empty += 1
            continue
        if not re.fullmatch(r"\d+", tid):
            malformed.append({"line": lineno, "id": tid, "text": line[:120]})
            continue
        cur.append({
            "id": int(tid), "form": cols[1], "lemma": cols[2], "upos": cols[3],
            "xpos": cols[4], "feats": cols[5], "head": cols[6], "deprel": cols[7],
            "deps": cols[8], "misc": cols[9],
        })
    if cur:
        sentences.append(cur)
    return sentences, n_mwt, n_empty, n_comments, malformed

def analyze_split(sentences):
    upos = collections.Counter()
    xpos = collections.Counter()
    deprel = collections.Counter()
    feats_keys = collections.Counter()
    forms = collections.Counter()
    lemmas = collections.Counter()
    lengths = []
    n_tok = 0
    m_lemma = m_feats = m_misc = m_xpos = m_upos = m_form = 0
    n_arabic_chars = n_latin_chars = n_diacritic_chars = 0
    heads_bad = 0
    head_missing = 0
    roots = 0
    cycles = 0
    multi_root = 0
    non_projective = 0
    deps_nonempty = 0

    for sent in sentences:
        lengths.append(len(sent))
        ids = {t["id"] for t in sent}
        for t in sent:
            n_tok += 1
            upos[t["upos"]] += 1
            xpos[t["xpos"]] += 1
            deprel[t["deprel"]] += 1
            forms[t["form"]] += 1
            lemmas[t["lemma"]] += 1
            if t["lemma"] == "_": m_lemma += 1
            if t["feats"] == "_": m_feats += 1
            if t["misc"] == "_": m_misc += 1
            if t["xpos"] == "_": m_xpos += 1
            if t["upos"] == "_": m_upos += 1
            if t["form"] == "_": m_form += 1
            if t["feats"] != "_":
                for kv in t["feats"].split("|"):
                    if "=" in kv:
                        feats_keys[kv.split("=", 1)[0]] += 1
            if t["deps"] != "_":
                deps_nonempty += 1
            n_arabic_chars += len(ARABIC_RE.findall(t["form"]))
            n_latin_chars += len(LATIN_RE.findall(t["form"]))
            n_diacritic_chars += len(DIACRITICS_RE.findall(t["form"]))
            # HEAD validation
            h = t["head"]
            if h == "_":
                head_missing += 1
            elif not h.lstrip("-").isdigit():
                heads_bad += 1
            else:
                hi = int(h)
                if hi == 0:
                    roots += 1
                elif hi not in ids:
                    heads_bad += 1
        # cycle detection via head pointers
        hmap = {t["id"]: t["head"] for t in sent}
        for start in ids:
            seen = set()
            cur = start
            while cur in hmap and hmap[cur].lstrip("-").isdigit() and int(hmap[cur]) != 0:
                cur = int(hmap[cur])
                if cur in seen:
                    cycles += 1
                    break
                seen.add(cur)
        root_count = sum(1 for t in sent if t["head"] == "0")
        if root_count > 1:
            multi_root += 1

    return {
        "sentences": len(sentences),
        "tokens": n_tok,
        "unique_forms": len(forms),
        "unique_lemmas": len(lemmas),
        "upos": dict(upos.most_common()),
        "xpos": dict(xpos.most_common()),
        "deprel": dict(deprel.most_common()),
        "feats_keys": dict(feats_keys.most_common()),
        "missing": {
            "lemma_underscore": m_lemma, "feats_underscore": m_feats,
            "misc_underscore": m_misc, "xpos_underscore": m_xpos,
            "upos_underscore": m_upos, "form_underscore": m_form,
        },
        "sentence_length": {
            "min": min(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
            "mean": round(statistics.mean(lengths), 2) if lengths else 0,
            "median": statistics.median(lengths) if lengths else 0,
        },
        "script": {"arabic_chars": n_arabic_chars, "latin_chars": n_latin_chars,
                   "diacritic_or_tatweel_chars": n_diacritic_chars},
        "dep": {"roots": roots, "head_missing": head_missing, "head_invalid": heads_bad,
                "cycles": cycles, "sentences_multi_root": multi_root,
                "tokens_with_deps": deps_nonempty},
    }

out = {"datasets": {}, "meta": {"source": "UD ZIPs read directly, official split files only"}}

for name, cfg in TASKS.items():
    print("Analysing", name)
    ds = {"language": cfg["lang"], "zip": os.path.basename(cfg["zip"]), "license": {}}
    all_sents = {}
    splits = {}
    with zipfile.ZipFile(cfg["zip"]) as zf:
        names = zf.namelist()
        # license/readme
        for suffix in ["LICENSE.txt", "README.md"]:
            member = f"{cfg['prefix']}/{suffix}"
            if member in names:
                data = zf.read(member).decode("utf-8", errors="replace")
                ds["license"][suffix] = {"size": len(data.encode("utf-8")), "head": data[:400]}
        for split, fn in cfg["files"].items():
            member = f"{cfg['prefix']}/{fn}"
            raw = zf.read(member)
            text = raw.decode("utf-8")
            sents, n_mwt, n_empty, n_comments, malformed = parse_conllu(text, split)
            all_sents[split] = sents
            st = analyze_split(sents)
            st.update({"multiword_tokens": n_mwt, "empty_nodes": n_empty,
                       "comment_lines": n_comments, "malformed_lines": len(malformed),
                       "malformed_sample": malformed[:5],
                       "file_bytes": len(raw)})
            splits[split] = st
            print(f"  {split}: sentences={st['sentences']} tokens={st['tokens']} mwt={n_mwt} empty={n_empty} malformed={len(malformed)}")

    # duplicates across splits: normalized sentence = lowercase forms joined by space
    norm = {}
    for split, sents in all_sents.items():
        norm[split] = [" ".join(t["form"].lower() for t in s) for s in sents]
    dup = {}
    for a in norm:
        for b in norm:
            if a < b:
                seta, setb = set(norm[a]), set(norm[b])
                inter = seta & setb
                dup[f"{a}__{b}"] = {"overlap_sentences": len(inter),
                                    "pct_of_smaller": round(100 * len(inter) / max(1, min(len(seta), len(setb))), 3)}
    # exact duplicate sentences within split
    within = {}
    for split, lst in norm.items():
        c = collections.Counter(lst)
        within[split] = sum(v - 1 for v in c.values() if v > 1)
    ds["splits"] = splits
    ds["cross_split_duplicates"] = dup
    ds["within_split_duplicate_sentences"] = within
    out["datasets"][name] = ds

# physical identity POS vs parsing
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

ident = {}
PARSING_DIRS = {
    "Arabic-PADT": "Arabic UD Arabic-PADT",
    "English-EWT": "English UD English-EWT",
    "French-GSD": "French UD French-GSD",
}
for name, cfg in TASKS.items():
    par = os.path.join(DS, "parsing", PARSING_DIRS[name], os.path.basename(cfg["zip"]))
    ident[name] = {"pos_sha256": sha(cfg["zip"]), "parsing_sha256": sha(par),
                   "same_file": sha(cfg["zip"]) == sha(par)}
out["pos_parsing_identity"] = ident

with open(os.path.join(ROOT, "ANALYSIS", "MASTER", "output", "ud_stats.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print("WROTE output/ud_stats.json")
