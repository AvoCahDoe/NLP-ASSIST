"""Crée ``docs/RESULTATS.md`` et les figures de ``docs/figures/`` à partir de ``docs/resultats/*.json``.

    python scripts/make_results.py

Aucun chiffre n'est écrit à la main : tout vient des fichiers enregistrés par l'entraînement.
"""

from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FuncFormatter, MaxNLocator

DOCS = Path(__file__).resolve().parents[1] / "docs"
FIGURES = DOCS / "figures"
BLUE, ORANGE, INK, SOFT, LINE = "#257de0", "#f47230", "#161b26", "#566074", "#d3d9e3"
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
NAMES = {
    "cnn": "CNN", "rnn": "RNN simple", "lstm": "LSTM", "gru": "GRU", "lstm_sans_masque": "LSTM sans masque",
    "bilstm": "Bi-LSTM", "bilstm_crf": "Bi-LSTM-CRF", "cbow": "Word2Vec CBOW", "skipgram": "Word2Vec Skip-gram",
    "fasttext": "FastText", "glove": "GloVe",
}
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "axes.edgecolor": LINE,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
})


# ------------------------------------------------------------------ mise en forme
def rounded(x: float, digits: int) -> str:
    value = Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP)
    return f"{value:,}".replace(",", " ").replace(".", ",")


def pc(x: float) -> str:
    return rounded(float(Decimal(str(x)) * 100), 1) + " %"


def n(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def gap(a: float, b: float) -> str:
    value = float((Decimal(str(a)) - Decimal(str(b))) * 100)
    return ("+" if value > 0 else "") + rounded(value, 1) + " pts"


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(c).replace("|", "\\|").replace("<", "&lt;") for c in line) + " |" for line in lines)


# ------------------------------------------------------------------------ figures
def curve(ax, points: list[dict], measure: str, title: str, x: str = "epoch", best: int | None = None, share: bool = False):
    xs = [p[x] for p in points]
    ends = []
    for key, color, label in (("train", BLUE, "train"), ("val", ORANGE, "validation")):
        if f"{key}_{measure}" not in points[0]:
            continue
        ys = [p[f"{key}_{measure}"] for p in points]
        ax.plot(xs, ys, color=color, linewidth=2, label=label, marker="o", markersize=4)
        ends.append([ys[-1], label])
    ax.margins(y=0.08)
    low, high = ax.get_ylim()
    ends.sort()
    if len(ends) == 2 and ends[1][0] - ends[0][0] < 0.09 * (high - low):  # étiquettes trop proches
        middle, half = (ends[0][0] + ends[1][0]) / 2, 0.045 * (high - low)
        ends[0][0], ends[1][0] = middle - half, middle + half
    for y, label in ends:
        ax.annotate(label, (1.02, y), xycoords=("axes fraction", "data"), va="center", fontsize=9)
    if best is not None:
        ax.axvline(best, color=INK, linewidth=0.8, linestyle=(0, (3, 4)), label="époque gardée")
    ax.set_title(title)
    ax.set_xlabel("Époque" if x == "epoch" else "Messages d'entraînement")
    ax.grid(axis="y", color=LINE, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g} %".replace(".", ",") if share else f"{v:g}".replace(".", ",")))


def confusion(ax, data: list[list[int]], labels: list[str], title: str) -> None:
    shares = [[v / max(1, sum(row)) for v in row] for row in data]
    steps = [[0 if v == 0 else min(6, 1 + int(s * 5.999)) for v, s in zip(row, line)] for row, line in zip(data, shares)]
    ax.imshow(steps, cmap=ListedColormap(RAMP), vmin=0, vmax=6)
    size = 8 if len(labels) > 2 else 11
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            ax.text(j, i, f"{n(v)}\n{pc(shares[i][j])}", ha="center", va="center", fontsize=size,
                    color="white" if steps[i][j] >= 4 else INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks([k - 0.5 for k in range(1, len(labels))], minor=True)
    ax.set_yticks([k - 0.5 for k in range(1, len(labels))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(title)


def finish(fig, name: str, legend_from=None) -> None:
    if legend_from is not None:
        handles, labels = legend_from.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper left", ncols=3, frameon=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=130, facecolor="white")
    plt.close(fig)


def grid(rows: int, columns: int, width: float = 4.3, height: float = 3.0):
    return plt.subplots(rows, columns, figsize=(width * columns, height * rows + 0.4), layout="constrained", squeeze=False)


# ----------------------------------------------------------------- parties du rapport
def head(title: str, data: dict, comment: dict) -> list[str]:
    return [f"## {title}", comment.get("use", ""), f"### Données et modifications : {data['dataset']}",
            table(["Étape", "Ce qui a été fait"], data["preparation"]), "### Réglages", table(["Réglage", "Valeur"], data["settings"])]


def reading(comment: dict) -> list[str]:
    return ["### Ce que l'on observe", "\n".join(f"- {t}" for t in comment.get("reading", []))]


def figure(name: str, text: str) -> str:
    return f"![{text}](figures/{name})"


def sentiment(key: str, title: str, data: dict, comment: dict) -> list[str]:
    models = data["models"]
    fig, axes = grid(len(models), 2)
    for row, (name, m) in zip(axes, models.items()):
        curve(row[0], m["curve"], "loss", f"{NAMES[name]} : perte", best=m["best_epoch"])
        curve(row[1], m["curve"], "accuracy", f"{NAMES[name]} : exactitude", best=m["best_epoch"], share=True)
    finish(fig, f"{key}_courbes.png", axes[0][0])
    fig, axes = grid(len(models), 2, 3.8, 3.1)
    for row, (name, m) in zip(axes, models.items()):
        for ax, part in zip(row, ("train", "test")):
            confusion(ax, m[part]["confusion"], ["négatif", "positif"], f"{NAMES[name]}, {part}")
    finish(fig, f"{key}_confusion.png")
    rows = [[NAMES[k], pc(m["train"]["accuracy"]), pc(m["test"]["accuracy"]), gap(m["train"]["accuracy"], m["test"]["accuracy"]),
             pc(m["test"]["precision"]), pc(m["test"]["recall"]), pc(m["train"]["f1"]), pc(m["test"]["f1"]),
             f"{m['best_epoch']} sur {len(m['curve'])}", f"{m['seconds']} s"] for k, m in models.items()]
    return [*head(title, data, comment), "### Scores sur le train et sur le test",
            table(["Modèle", "Exactitude train", "Exactitude test", "Écart", "Précision test", "Rappel test", "F1 train", "F1 test",
                   "Époque gardée", "Durée"], rows),
            "### Courbes d'apprentissage", figure(f"{key}_courbes.png", f"Courbes de perte et d'exactitude, {title}"),
            "### Matrices de confusion", figure(f"{key}_confusion.png", f"Matrices de confusion, {title}"), *reading(comment)]


def ner(data: dict, comment: dict) -> list[str]:
    models = data["models"]
    fig, axes = grid(len(models), 2)
    for row, (name, m) in zip(axes, models.items()):
        unit = "par phrase" if name == "bilstm_crf" else "par mot"
        curve(row[0], m["curve"], "loss", f"{NAMES[name]} : perte {unit}", best=m["best_epoch"])
        curve(row[1], m["curve"], "f1", f"{NAMES[name]} : F1 par entité", best=m["best_epoch"], share=True)
    finish(fig, "ner_courbes.png", axes[0][0])
    fig, axes = grid(len(models), 2, 5.6, 5.0)
    for row, (name, m) in zip(axes, models.items()):
        confusion(row[0], m["train"]["confusion"], data["tags"], f"{NAMES[name]}, train")
        confusion(row[1], m["confusion"], data["tags"], f"{NAMES[name]}, test")
    finish(fig, "ner_confusion.png")
    scores = [[NAMES[k], pc(m["train"]["all"]["f1"]), pc(m["all"]["f1"]), gap(m["train"]["all"]["f1"], m["all"]["f1"]),
               pc(m["all"]["precision"]), pc(m["all"]["recall"]), pc(m["token_accuracy"]), n(m["invalid_sentences"]),
               f"{m['best_epoch']} sur {len(m['curve'])}", f"{m['seconds']} s"] for k, m in models.items()]
    keys = ("fr", "en", "ar", "PER", "ORG", "LOC")
    return [*head("Entités nommées", data, comment), "### Scores sur le train et sur le test",
            "Une entité compte seulement si ses limites et son type sont exacts.",
            table(["Modèle", "F1 train", "F1 test", "Écart", "Précision test", "Rappel test", "Étiquettes justes (test)",
                   "Phrases avec une suite BIO impossible (test)", "Époque gardée", "Durée"], scores),
            "F1 sur le test, par langue et par type :",
            table(["Modèle", "Français", "Anglais", "Arabe", "Personnes", "Organisations", "Lieux"],
                  [[NAMES[k], *(pc(m[c]["f1"]) for c in keys)] for k, m in models.items()]),
            "### Courbes d'apprentissage",
            "Les pertes des deux modèles ne se comparent pas : l'une est calculée par mot, l'autre par phrase entière.",
            figure("ner_courbes.png", "Courbes de perte et de F1 des modèles d'entités"),
            "### Matrices de confusion", "Elles comptent les mots. Le pourcentage est la part de la ligne.",
            figure("ner_confusion.png", "Matrices de confusion des étiquettes BIO"), *reading(comment)]


def spam(data: dict, comment: dict) -> list[str]:
    models = data["models"]
    fig, axes = grid(1, len(models))
    for ax, (name, m) in zip(axes[0], models.items()):
        curve(ax, m["curve"], "f1", f"{name} : F1", x="messages", share=True)
    finish(fig, "spam_courbes.png", axes[0][0])
    fig, axes = grid(len(models), 2, 3.8, 3.1)
    for row, (name, m) in zip(axes, models.items()):
        confusion(row[0], m["train"]["confusion"], ["normal", "spam"], f"{name}, train")
        confusion(row[1], m["confusion"], ["normal", "spam"], f"{name}, test")
    finish(fig, "spam_confusion.png")
    rows = [[k, f"{pc(m['kfold_f1_mean'])} ± {pc(m['kfold_f1_std'])}", pc(m["train"]["f1"]), pc(m["f1"]), gap(m["train"]["f1"], m["f1"]),
             pc(m["precision"]), pc(m["recall"]), pc(m["accuracy"])] for k, m in models.items()]
    return [*head("Spam", data, comment), f"Modèle retenu : {data['selected']}.", "### Scores sur le train et sur le test",
            table(["Modèle", "F1 K-Fold", "F1 train", "F1 test", "Écart", "Précision test", "Rappel test", "Exactitude test"], rows),
            "### Courbes d'apprentissage",
            "Ces modèles n'ont pas d'époques. La courbe montre le F1 selon le nombre de messages d'entraînement, en moyenne sur les 5 folds.",
            figure("spam_courbes.png", "F1 selon la taille du train"),
            "### Matrices de confusion", figure("spam_confusion.png", "Matrices de confusion du spam"), *reading(comment)]


def seq2seq(data: dict, comment: dict) -> list[str]:
    m = data["models"]["seq2seq"]
    fig, axes = grid(1, 3)
    curve(axes[0][0], m["curve"], "loss", "Perte", best=m["best_epoch"])
    curve(axes[0][1], m["curve"], "bleu", "BLEU", best=m["best_epoch"])
    ax, by = axes[0][2], data["test_by_length"]
    bars = ax.bar([r["words"] for r in by], [r["bleu"] for r in by], color=BLUE, width=0.55)
    ax.bar_label(bars, [rounded(r["bleu"], 1) for r in by], padding=2, fontsize=9)
    ax.margins(y=0.12)
    ax.set_title("BLEU du test selon la longueur")
    ax.set_xlabel("Mots dans la phrase anglaise")
    finish(fig, "seq2seq_courbes.png", axes[0][0])
    rows = [[label, n(m[k]["sentences"]), rounded(m[k]["bleu"], 2), rounded(m[k]["loss"], 2), pc(m[k]["word_accuracy"])]
            for k, label in (("train", "Train (partie)"), ("val", "Validation"), ("test", "Test"))]
    return [*head("Traduction anglais → français", data, comment), "### Scores sur le train et sur le test",
            table(["Partie", "Phrases anglaises", "BLEU", "Perte", "Mots justes"], rows),
            "« Mots justes » : le décodeur reçoit la bonne traduction jusqu'au mot précédent.",
            "### Courbes d'apprentissage", figure("seq2seq_courbes.png", "Perte, BLEU et BLEU selon la longueur"),
            ("Pas de matrice de confusion : le modèle produit une phrase entière, et plusieurs traductions sont correctes. "
            "Le BLEU compare la phrase produite à toutes les références."),
            "### Exemples du test",
            table(["Anglais", "Modèle", "Référence"], [[e["en"], e["model"], e["reference"]] for e in data["examples"]]), *reading(comment)]


def generation(data: dict, comment: dict) -> list[str]:
    m = data["models"]["lstm_generation"]
    fig, axes = grid(1, 2)
    curve(axes[0][0], m["curve"], "loss", "Perte", best=m["best_epoch"])
    curve(axes[0][1], m["curve"], "perplexity", "Perplexité", best=m["best_epoch"])
    finish(fig, "generation_courbes.png", axes[0][0])
    rows = [[label, n(m[k]["words"]), rounded(m[k]["perplexity"], 1), pc(m[k]["top1"]), pc(m[k]["top5"])]
            for k, label in (("train", "Train"), ("val", "Validation"), ("test", "Test"))]
    return [*head("Génération de texte", data, comment), "### Scores sur le train et sur le test",
            table(["Partie", "Mots", "Perplexité", "Mot suivant trouvé", "Trouvé parmi les 5 premiers"], rows),
            "### Courbes d'apprentissage", figure("generation_courbes.png", "Perte et perplexité"),
            ("Pas de matrice de confusion : chaque mot du vocabulaire serait une classe, soit plus de 10 000 lignes et colonnes. "
            "Le taux de mots trouvés la remplace."), *reading(comment)]


def vectors(data: dict, comment: dict) -> list[str]:
    fig, axes = grid(1, 1, 5.5)
    curve(axes[0][0], [{"epoch": i + 1, "train_loss": v} for i, v in enumerate(data["glove_loss"])], "loss", "GloVe : perte moyenne")
    finish(fig, "vecteurs_glove.png")
    algos = list(data["seconds"])
    return [*head("Vecteurs de mots", data, comment), "### Modèles entraînés",
            table(["Modèle", "Mots gardés", "Durée"], [[NAMES[k], n(data["vocabulary"][k]), f"{data['seconds'][k]} s"] for k in algos]),
            "### Courbe d'apprentissage", figure("vecteurs_glove.png", "Perte de GloVe"),
            ("Pas de test ni de matrice de confusion : ces modèles apprennent sans étiquettes, il n'y a donc pas de bonne réponse à comparer. "
            "Nous n'avons pas enregistré la perte de Word2Vec et de FastText. On juge les vecteurs par les mots voisins."),
            "### Mots les plus proches",
            table(["Mot", *(NAMES[k] for k in algos)],
                  [[w, *(", ".join(by[k]) for k in algos)] for w, by in data["neighbors"].items()]), *reading(comment)]


def main() -> None:
    r = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (DOCS / "resultats").glob("*.json")}
    c = r.get("commentaires", {})
    parts = [
        ["# Résultats détaillés",
         ("Pour chaque cas d'usage : les données et leurs modifications, le modèle et ses réglages, les scores sur le train et sur le test, "
         "les courbes et les matrices de confusion. L'application montre la même chose dans la page « Résultats »."),
         ("Le modèle gardé est celui de la meilleure époque en validation. Le test sert une seule fois, à la fin. "
         "Les courbes du train sont mesurées sans dropout, sur une partie fixe du train ; les scores des tableaux portent sur le train entier, "
         "sauf pour la traduction."),
         "Ce fichier est créé par `python scripts/make_results.py` à partir de `docs/resultats/`."],
        sentiment("sentiment_fr", "Sentiment en français", r["sentiment_fr"], c.get("sentiment_fr", {})),
        sentiment("sentiment_en", "Sentiment en anglais", r["sentiment_en"], c.get("sentiment_en", {})),
        ner(r["ner"], c.get("ner", {})), spam(r["spam"], c.get("spam", {})), seq2seq(r["seq2seq"], c.get("seq2seq", {})),
        generation(r["generation"], c.get("generation", {})), vectors(r["vectors"], c.get("vectors", {})),
    ]
    text = "\n\n".join(block for part in parts for block in part if block)
    (DOCS / "RESULTATS.md").write_text(text + "\n", encoding="utf-8", newline="\n")
    print("docs/RESULTATS.md et", len(list(FIGURES.glob("*.png"))), "figures")


if __name__ == "__main__":
    main()
