#!/usr/bin/env python3
import yaml

with open(r"C:\Users\USER\Desktop\PDF_NLP_ASSISTANT\configs\models.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

models = data.get("models", [])
for m in models:
    cu = m.get('commercial_use')
    lic = m.get('license')
    lic_status = m.get('license_status')
    mid = m.get('id')
    if cu is not None:
        print(f"{mid}: commercial_use={cu}, license={lic}, license_status={lic_status}")