import fitz
import os

pdf_files = [
    'cours nlp/chapitre 1 Introduction au NLP(2).pdf',
    'cours nlp/chapitre 2 nlp.pdf',
    'cours nlp/chapitre3 nlp.pdf',
    'cours nlp/Chapitre4_NLP_Deep_Learning_...............pdf'
]

for pdf_path in pdf_files:
    full_path = os.path.join('C:\\Users\\USER\\Desktop\\PDF_NLP_ASSISTANT', pdf_path)
    if os.path.exists(full_path):
        try:
            doc = fitz.open(full_path)
            print(f'{pdf_path}: {doc.page_count} pages')
        except Exception as e:
            print(f'{pdf_path}: ERROR - {e}')
    else:
        print(f'{pdf_path}: FILE NOT FOUND')

# Also check TP4
tp4_path = 'TP4_NLP_Deep_Learning_enonce_261209_091441.pdf'
full_tp4 = os.path.join('C:\\Users\\USER\\Desktop\\PDF_NLP_ASSISTANT', tp4_path)
if os.path.exists(full_tp4):
    doc = fitz.open(full_tp4)
    print(f'{tp4_path}: {doc.page_count} pages')
else:
    print(f'{tp4_path}: FILE NOT FOUND')
