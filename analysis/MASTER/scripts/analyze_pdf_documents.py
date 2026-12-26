# -*- coding: utf-8 -*-
"""Measured PDF-documents audit: DocLayNet_extra.zip metadata + GovDocs1 sample."""
import os, zipfile, json, random, collections, statistics, io

ROOT = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT"
Z = os.path.join(ROOT, "DATASETS", "PDF DOCUMENTS", "DocLayNet", "DocLayNet_extra.zip")
GOV = os.path.join(ROOT, "DATASETS", "PDF_DOCUMENTS", "03_GOVDOCS1_SAMPLE", "sample")

out = {}

# ---------------- DocLayNet
with zipfile.ZipFile(Z) as zf:
    infos = zf.infolist()
    js = [i for i in infos if i.filename.lower().endswith(".json")]
    pdfs = [i for i in infos if i.filename.lower().endswith(".pdf")]
    js_hash = {os.path.splitext(os.path.basename(i.filename))[0] for i in js}
    pdf_hash = {os.path.splitext(os.path.basename(i.filename))[0] for i in pdfs}
    random.seed(42)
    sample = random.sample(js, 300)
    cats = collections.Counter()
    colls = collections.Counter()
    num_pages = []
    cells = []
    keys = collections.Counter()
    cell_keys = collections.Counter()
    pdf_bytes = 0
    for i in sample:
        data = json.loads(zf.read(i).decode("utf-8"))
        keys.update(data.keys())
        md = data.get("metadata", {})
        cats[md.get("doc_category")] += 1
        colls[md.get("collection")] += 1
        if md.get("num_pages"): num_pages.append(md["num_pages"])
        cl = data.get("cells", [])
        cells.append(len(cl))
        for c in cl[:50]: cell_keys.update(c.keys())
    # pdf sizes
    for i in pdfs[:2000]:
        pdf_bytes += i.file_size
    out["DocLayNet_extra"] = {
        "zip_bytes": os.path.getsize(Z),
        "members": len(infos), "json_files": len(js), "pdf_files": len(pdfs),
        "json_pdf_matched": len(js_hash & pdf_hash),
        "pdf_without_json": len(pdf_hash - js_hash), "json_without_pdf": len(js_hash - pdf_hash),
        "json_top_keys_sample300": dict(keys),
        "cell_keys_sample": dict(cell_keys),
        "doc_categories_sample300": dict(cats.most_common()),
        "collections_sample300": dict(colls.most_common()),
        "num_pages_stats": {"n": len(num_pages), "min": min(num_pages), "max": max(num_pages),
                            "mean": round(statistics.mean(num_pages), 2),
                            "median": statistics.median(num_pages)} if num_pages else {},
        "cells_per_page_sample": {"n": len(cells), "min": min(cells), "max": max(cells),
                                   "mean": round(statistics.mean(cells), 2),
                                   "median": statistics.median(cells), "total": sum(cells)},
        "mean_pdf_bytes_first2000": round(pdf_bytes / 2000, 1),
        "has_layout_category_annotations": any(k for k in cell_keys if k in ("category", "label", "class")),
        "note": "JSON = per-page text cells (bbox, text, font) + metadata; no COCO layout category field observed in sample",
    }

# ---------------- GovDocs1 sample
files = sorted(f for f in os.listdir(GOV) if f.lower().endswith(".pdf"))
sizes = [os.path.getsize(os.path.join(GOV, f)) for f in files]
out["GovDocs1_sample"] = {
    "pdf_files": len(files),
    "total_bytes": sum(sizes),
    "mean_bytes": round(statistics.mean(sizes), 1),
    "median_bytes": statistics.median(sizes),
    "min_bytes": min(sizes), "max_bytes": max(sizes),
}

try:
    import pypdf
    random.seed(1)
    sample = random.sample(files, min(200, len(files)))
    pages, has_text, multipage, encrypted, broken = [], 0, 0, 0, 0
    for f in sample:
        try:
            r = pypdf.PdfReader(os.path.join(GOV, f))
            if r.is_encrypted: encrypted += 1
            n = len(r.pages)
            pages.append(n)
            if n > 1: multipage += 1
            txt = ""
            for p in r.pages[:3]:
                txt += (p.extract_text() or "")
            if txt.strip(): has_text += 1
        except Exception:
            broken += 1
    out["GovDocs1_sample"].update({
        "pdf_sampled": len(sample),
        "pages_stats": {"n": len(pages), "min": min(pages), "max": max(pages),
                        "mean": round(statistics.mean(pages), 2), "median": statistics.median(pages),
                        "total_pages_sampled": sum(pages)},
        "multipage_docs": multipage,
        "with_extractable_text_first3_pages": has_text,
        "encrypted": encrypted,
        "unreadable": broken,
    })
except Exception as e:
    out["GovDocs1_sample"]["pypdf_error"] = str(e)

out["PubLayNet"] = {"present": False, "note": "folder exists but is empty"}
out["GovDocs1_pdf_source_other_folder"] = {"present": False, "note": "'PDF DOCUMENTS/GovDocs1 PDF Source' folder is empty; PDFs live in PDF_DOCUMENTS/03_GOVDOCS1_SAMPLE"}

with open(os.path.join(ROOT, "ANALYSIS", "MASTER", "output", "pdf_stats.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=1))
