"""Télécharge les données et les modèles de langue du cours (environ 500 Mo).

    python scripts/setup_course.py

Un fichier déjà présent n'est pas téléchargé à nouveau.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "DATASETS"
STANZA = ROOT / "storage" / "models" / "stanza"
NLTK = Path(sys.prefix) / "nltk_data"

HF = "https://huggingface.co/datasets"
SPLITS = ("train", "validation", "test")
FILES = {
    **{f"SENTIMENT/imdb/{s}.parquet": f"{HF}/stanfordnlp/imdb/resolve/main/plain_text/{s}-00000-of-00001.parquet"
       for s in ("train", "test")},
    **{f"SENTIMENT/allocine/{s}.parquet": f"{HF}/tblard/allocine/resolve/main/allocine/{s}-00000-of-00001.parquet"
       for s in SPLITS},
    **{f"NER_WIKIANN/{lang}/{s}.parquet": f"{HF}/unimelb-nlp/wikiann/resolve/main/{lang}/{s}-00000-of-00001.parquet"
       for lang in ("fr", "en", "ar") for s in SPLITS},
    "SEQ2SEQ/fra-eng.zip": "https://storage.googleapis.com/download.tensorflow.org/data/fra-eng.zip",
    "GENERATION/verne.txt": "https://www.gutenberg.org/cache/epub/800/pg800.txt",
    "GENERATION/verne_5097.txt": "https://www.gutenberg.org/cache/epub/5097/pg5097.txt",
    "GENERATION/verne_4791.txt": "https://www.gutenberg.org/cache/epub/4791/pg4791.txt",
    "TP1/sms_spam.parquet": f"{HF}/ucirvine/sms_spam/resolve/main/plain_text/train-00000-of-00001.parquet",
    "TP1/cnn_test.parquet": f"{HF}/abisee/cnn_dailymail/resolve/main/3.0.0/test-00000-of-00001.parquet",
    "TP1/drugprot.parquet": f"{HF}/OpenMed/drugprot-parquet/resolve/main/data/train.parquet",
}
TWEETS = (
    "https://datasets-server.huggingface.co/rows?dataset=TNE-AI%2Fcustomer-support-on-twitter-conversation"
    "&config=default&split=train&offset={}&length=100"
)


def download(name: str, url: str) -> str:
    target = DATA / name
    if target.is_file():
        return f"présent     {name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")  # un téléchargement coupé ne compte pas comme présent
    with urllib.request.urlopen(url, timeout=60) as source, partial.open("wb") as out:
        shutil.copyfileobj(source, out)
    partial.replace(target)
    return f"téléchargé  {name}"


def download_tweets() -> str:
    target = DATA / "TP1" / "tweets_support.json"
    if target.is_file():
        return "présent     TP1/tweets_support.json"
    rows = []
    for offset in range(0, 790_000, 40_000):  # 20 blocs de 100 conversations, répartis dans le corpus
        with urllib.request.urlopen(TWEETS.format(offset), timeout=60) as source:
            rows += [r["row"] for r in json.load(source)["rows"]]
    target.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return "téléchargé  TP1/tweets_support.json"


def main() -> int:
    failed = []
    with ThreadPoolExecutor(4) as pool:
        jobs = {name: pool.submit(download, name, url) for name, url in FILES.items()}
        for name, job in jobs.items():
            try:
                print(job.result())
            except OSError as exc:
                failed.append(name)
                print(f"ÉCHEC       {name} : {exc}")
    try:
        print(download_tweets())
    except OSError as exc:
        failed.append("tweets")
        print(f"ÉCHEC       TP1/tweets_support.json : {exc}")

    import nltk

    for package in (
        "punkt_tab", "wordnet", "omw-1.4", "stopwords", "averaged_perceptron_tagger_eng", "maxent_ne_chunker_tab", "words",
    ):
        if not nltk.download(package, download_dir=str(NLTK), quiet=True):
            failed.append(package)
    for model in ("fr_core_news_sm", "en_core_web_sm"):
        if importlib.util.find_spec(model) is None:
            command = [sys.executable, "-m", "spacy", "download", model]
            if subprocess.run(command, check=False).returncode:
                failed.append(model)
    if not (STANZA / "ar").is_dir():
        import stanza

        stanza.download("ar", model_dir=str(STANZA), package="padt", processors="tokenize,mwt,pos,lemma,depparse")

    print("Échecs : " + ", ".join(failed) if failed else "Tout est prêt.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
