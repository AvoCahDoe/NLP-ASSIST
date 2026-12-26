import fitz
import sys

pdf_files = [
    'cours nlp/chapitre 2.pdf',
    'cours nlp/chapitre3.pdf',
    'cours nlp/Chapitre4_NLP_Deep_Learning_...............pdf'
]

for pdf_path in pdf_files:
    print(f'=== {pdf_path} ===')
    try:
        doc = fitz.open(pdf_path)
        print(f'Pages: {doc.page_count}')
        for i, page in enumerate(doc):
            text = page.get_text()
            print(f'--- Page {i+1} ---')
            print(text[:3000])
            print()
    except Exception as e:
        print(f'Error reading {pdf_path}: {e}')
    print()
