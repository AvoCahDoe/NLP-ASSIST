#!/usr/bin/env python3
import uvicorn
import sys

if __name__ == "__main__":
    uvicorn.run(
        "pdf_nlp_assistant.api.app:app",
        host="127.0.0.1",
        port=8000,
        log_level="info",
        access_log=False,
    )