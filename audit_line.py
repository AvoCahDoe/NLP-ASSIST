with open(r'C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\src/pdf_nlp_assistant/ui/streamlit_app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    if len(lines) > 1365:
        print(f'Ligne 1366: {lines[1365].rstrip()}')
    for i, line in enumerate(lines, 1):
        if '_section_pdf_processing' in line:
            print(f'Ligne {i}: {line.rstrip()}')