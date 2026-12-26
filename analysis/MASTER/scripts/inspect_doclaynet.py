# -*- coding: utf-8 -*-
"""Inspect DocLayNet_extra.zip: JSON schema, sample annotations, PDF/JSON correspondence, page counts."""
import os, zipfile, json, random, collections, statistics

Z = r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\DATASETS\PDF DOCUMENTS\DocLayNet\DocLayNet_extra.zip"

with zipfile.ZipFile(Z) as zf:
    infos = zf.infolist()
    js = [i for i in infos if i.filename.lower().endswith(".json")]
    pdfs = [i for i in infos if i.filename.lower().endswith(".pdf")]
    print("json", len(js), "pdf", len(pdfs))
    js_hash = {os.path.splitext(os.path.basename(i.filename))[0] for i in js}
    pdf_hash = {os.path.splitext(os.path.basename(i.filename))[0] for i in pdfs}
    print("matched", len(js_hash & pdf_hash), "json_only", len(js_hash - pdf_hash), "pdf_only", len(pdf_hash - js_hash))
    print("sample JSON names", [i.filename for i in js[:3]])
    print("sample PDF names", [i.filename for i in pdfs[:3]])
    # read 3 JSONs
    for i in js[:3]:
        data = json.loads(zf.read(i).decode("utf-8"))
        print("=" * 70)
        print(i.filename, "size", i.file_size)
        print("keys", list(data.keys()) if isinstance(data, dict) else type(data))
        print(json.dumps(data, ensure_ascii=False)[:2500])
    # sample 500 JSONs for category/page/box stats
    random.seed(42)
    sample = random.sample(js, min(500, len(js)))
    cats = collections.Counter()
    pages = []
    boxes = []
    page_dims = []
    bad = 0
    for i in sample:
        try:
            data = json.loads(zf.read(i).decode("utf-8"))
        except Exception:
            bad += 1; continue
        if isinstance(data, dict):
            pg = data.get("pages", data.get("page", None))
            if isinstance(pg, list):
                pages.append(len(pg))
                for p in pg:
                    for c in (p.get("cells") or p.get("annotations") or []):
                        cats[c.get("category", c.get("label", "?"))] += 1
                        boxes.append(1)
            elif isinstance(data, dict):
                pass
    print("=" * 70)
    print("sample", len(sample), "bad", bad, "pages_dist", collections.Counter(pages).most_common(10))
    print("categories", cats.most_common(30))
    print("total boxes in sample", len(boxes))
    # PDF page counts on 50 sample PDFs
    try:
        import pypdf
        n_pages = []
        texts = 0
        for i in random.sample(pdfs, min(50, len(pdfs))):
            try:
                reader = pypdf.PdfReader(__import__("io").BytesIO(zf.read(i)))
                n_pages.append(len(reader.pages))
                if any((p.extract_text() or "").strip() for p in reader.pages[:3]):
                    texts += 1
            except Exception:
                n_pages.append(-1)
        print("PDF sample pages:", collections.Counter(n_pages).most_common(10), "with_text", texts, "/", len(n_pages))
    except Exception as e:
        print("pypdf unavailable/error:", e)
