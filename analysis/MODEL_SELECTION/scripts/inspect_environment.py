# -*- coding: utf-8 -*-
"""Hardware and software environment inspection (read-only, no benchmark)."""
import os, sys, platform, shutil, json, subprocess, ctypes

def total_ram():
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEMORYSTATUSEX(); m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys, m.ullAvailPhys
    return None, None

out = {
    "os": platform.platform(),
    "machine": platform.machine(),
    "python": sys.version.split()[0],
    "python_executable": sys.executable,
    "cpu_physical_logical": os.cpu_count(),
    "processor": platform.processor(),
    "cwd": os.getcwd(),
}
ram_total, ram_avail = total_ram()
out["ram_total_go"] = round(ram_total / 1024**3, 2) if ram_total else None
out["ram_available_go"] = round(ram_avail / 1024**3, 2) if ram_avail else None
du = shutil.disk_usage("C:\\")
out["disk_c_free_go"] = round(du.free / 1024**3, 2)
out["disk_c_total_go"] = round(du.total / 1024**3, 2)

# GPU
gpu = None
for cmd in ["nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"]:
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            gpu = r.stdout.strip()
    except Exception:
        pass
out["gpu_nvidia_smi"] = gpu or "aucun GPU NVIDIA détecté (ou nvidia-smi absent)"

# libraries
libs = {}
for mod in ["torch", "torchaudio", "torchvision", "transformers", "datasets", "tokenizers",
            "sentence_transformers", "spacy", "stanza", "sklearn", "numpy", "pandas",
            "pyarrow", "pymupdf", "fitz", "pdfplumber", "pypdf", "pytesseract", "easyocr",
            "paddleocr", "doctr", "docling", "layoutparser", "onnxruntime", "openai", "whisper"]:
    try:
        m = __import__(mod)
        libs[mod] = getattr(m, "__version__", "présent (version inconnue)")
    except Exception as e:
        libs[mod] = f"absent ({type(e).__name__})"
out["libraries"] = libs

print(json.dumps(out, ensure_ascii=False, indent=2))
