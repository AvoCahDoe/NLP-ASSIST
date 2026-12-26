import subprocess, sys, os

os.chdir(r'C:\Users\USER\Desktop\PDF_NLP_ASSISTANT')
proc = subprocess.Popen(
    [sys.executable, '-m', 'streamlit', 'run', 'src\\pdf_nlp_assistant\\ui\\streamlit_app.py',
     '--server.port', '8501', '--server.headless', 'true'],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
print(f"Streamlit started PID {proc.pid}")
import time
time.sleep(5)