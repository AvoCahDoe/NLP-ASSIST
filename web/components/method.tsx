import type { ReactNode } from "react";

/* Formules en MathML, affichées par le navigateur sans bibliothèque. Tout le contenu est écrit ici : rien ne vient de l'utilisateur. */
const i = (s: string) => `<mi>${s}</mi>`;
const n = (s: string | number) => `<mn>${s}</mn>`;
const o = (s: string) => `<mo>${s}</mo>`;
const t = (s: string) => `<mtext>${s.replace(/^ | $/g, "\u00a0")}</mtext>`;
const r = (...s: string[]) => `<mrow>${s.join("")}</mrow>`;
const sub = (a: string, b: string) => `<msub>${r(a)}${r(b)}</msub>`;
const sup = (a: string, b: string) => `<msup>${r(a)}${r(b)}</msup>`;
const both = (a: string, b: string, c: string) => `<msubsup>${r(a)}${r(b)}${r(c)}</msubsup>`;
const frac = (a: string, b: string) => `<mfrac>${r(a)}${r(b)}</mfrac>`;
const root = (a: string) => `<msqrt>${a}</msqrt>`;
const hat = (a: string) => `<mover accent="true">${r(a)}${o("^")}</mover>`;
const tilde = (a: string) => `<mover accent="true">${r(a)}${o("~")}</mover>`;
const arrow = (a: string, right: boolean) => `<mover accent="true">${r(a)}${o(right ? "→" : "←")}</mover>`;
const under = (a: string, b: string) => `<munder>${r(a)}${r(b)}</munder>`;
const sum = (low: string, high?: string) => (high ? `<munderover>${o("∑")}${r(low)}${r(high)}</munderover>` : `<munder>${o("∑")}${r(low)}</munder>`);
const p = (...s: string[]) => r(o("("), ...s, o(")"));
const eq = o("="), plus = o("+"), minus = o("−"), times = o("×"), dot = o("·"), comma = o(","), had = o("⊙"), bar = o("|");
const fn = (name: string, ...args: string[]) => r(i(name), p(...args));
const norm = (a: string) => r(o("‖"), a, o("‖"));
const T = i("⊤");
const sp = `<mspace width="0.25em"/>`;
const prev = r(i("t"), minus, n(1));
const softmax = (score: string, all: string, j: string) => frac(sup(i("e"), score), r(sum(j), sup(i("e"), all)));

type Line = { name: string; math?: string | string[]; code?: string; text?: ReactNode };

const td = r(i("t"), comma, i("d"));
const tfNorm = frac(fn("f", td), r(sum(r(i("w"), o("∈"), i("d"))), fn("f", i("w"), comma, i("d"))));
const cosine = (a: string, b: string) => frac(r(a, dot, b), r(norm(a), norm(b)));
const gloveLoss = r(i("J"), eq, sum(r(i("i"), comma, i("j"))), fn("f", sub(i("X"), r(i("i"), i("j")))),
  sup(p(both(i("w"), i("i"), T), tilde(sub(i("w"), i("j"))), plus, sub(i("b"), i("i")), plus, tilde(sub(i("b"), i("j"))), minus, i("log"), sp, sub(i("X"), r(i("i"), i("j")))), n(2)));
const negative = (input: string, target: string) => r(i("L"), eq, minus, i("log"), sp, fn("σ", both(i("v"), i(target), T), input), minus,
  sum(r(i("k"), eq, n(1)), i("K")), i("log"), sp, fn("σ", minus, both(i("v"), sub(t("nég"), i("k")), T), input));
const gate = (name: string, w: string) => r(sub(i(name), i("t")), eq, fn("σ", sub(i("W"), i(w)), sub(i("x"), i("t")), plus, sub(i("U"), i(w)), sub(i("h"), prev), plus, sub(i("b"), i(w))));

const METHODS = {
  /* ---------- chapitre 2 */
  pipeline: [
    { name: "Ordre", text: "texte brut → abréviations → emojis → nombres → minuscules → ponctuation → tokens → mots vides → stemming ou lemmatisation" },
    { name: "Filtrage", math: r(sup(i("T"), o("′")), eq, o("{"), i("t"), o("∈"), i("T"), o(":"), i("t"), o("∉"), i("S"), t(" et "), bar, i("t"), bar, o("&gt;"), i("k"), o("}")),
      text: "T : les tokens, S : la liste des mots vides, k : la longueur minimale. Les nombres deviennent <NUM>." },
  ],
  tokens: [
    { name: "Mots", text: "spaCy coupe aux espaces, puis détache les préfixes et les suffixes (« $ », « ! »), sauf pour ses exceptions (« L.A. »). NLTK applique une suite d’expressions régulières." },
    { name: "Phrases", text: "« . », « ! » ou « ? » termine une phrase, sauf dans une abréviation ou un nombre. NLTK utilise Punkt, qui apprend les abréviations sur un corpus. spaCy déduit les limites de l’analyse syntaxique." },
    { name: "Notre règle", code: "« : » ou « ; »  +  espace  +  majuscule  →  nouvelle phrase" },
  ],
  stems: [
    { name: "Stemming", math: r(t("stem"), eq, fn("règles", t("mot"))), text: "Des règles sur les suffixes, sans dictionnaire : running → run, easily → easili. Le résultat n’est pas toujours un vrai mot." },
    { name: "Règle de Porter", code: "SSES → SS     IES → I     (m > 0) ATIONAL → ATE", text: "m compte les groupes voyelles-consonnes placés avant le suffixe : la dernière règle ne s’applique pas si le mot restant est trop court." },
    { name: "Lemmatisation", math: r(t("lemme"), eq, fn("dictionnaire", t("mot"), comma, t("catégorie"))), text: "meeting est meeting comme nom, et meet comme verbe. Le résultat est toujours un vrai mot." },
  ],
  pos: [
    { name: "Principe", math: r(sub(hat(i("y")), i("i")), eq, under(i("argmax"), i("y")), sp, i("P"), p(i("y"), bar, sub(t("mot"), i("i")), comma, t("contexte"))),
      text: "Pour chaque mot, le modèle garde l’étiquette y la plus probable. Le contexte permet de distinguer « plays » verbe et « plays » nom." },
    { name: "Modèles", text: "spaCy utilise un petit réseau de neurones, NLTK un perceptron, et Stanza un réseau récurrent pour l’arabe." },
  ],
  entities: [
    { name: "Principe", math: r(t("entité"), eq, p(t("début"), comma, t("fin"), comma, t("type"))),
      text: "Le modèle lit la phrase de gauche à droite et décide, pour chaque mot, s’il commence une entité, s’il la continue ou s’il est en dehors." },
    { name: "Schéma BIO", code: "Emmanuel B-PER   Macron I-PER   a O   visité O   Rabat B-LOC" },
    { name: "NLTK", text: "Deux étapes : les étiquettes grammaticales d’abord, puis le regroupement des noms propres par un classifieur (ne_chunk)." },
  ],
  dependencies: [
    { name: "Principe", math: r(t("relation"), p(t("tête"), o("→"), t("dépendant"))), text: "Chaque mot a une seule tête, sauf la racine." },
    { name: "Arbre", math: r(i("n"), t(" mots "), o("⇒"), i("n"), minus, n(1), t(" flèches et 1 racine")), text: "Relations les plus courantes : nsubj (sujet), obj (complément d’objet), det (déterminant), case (préposition)." },
    { name: "Exemple", code: "nsubj(mange → Marie)     obj(mange → pomme)     det(pomme → une)" },
  ],
  constituents: [
    { name: "Grammaire", code: "S → NP VP\nNP → Det N | Det N ADJP | Det ADJP N | PN | NP PP\nVP → V NP | V | V NP PP | V PP\nPP → P NP\nADJP → Adj",
      text: "Grammaire hors contexte : chaque règle remplace un symbole par une suite de symboles. L’analyseur cherche toutes les façons d’obtenir la phrase à partir de S. S’il en trouve plusieurs, la phrase est ambiguë." },
  ],
  matcher_token: [
    { name: "Motif", code: "[{\"POS\": \"NOUN\"}, {\"POS\": \"ADJ\"}]", text: "Une suite de conditions, une par mot. Ici, un nom suivi d’un adjectif. En français l’ordre inverse est aussi cherché ; en anglais, seul adjectif puis nom. En arabe, le motif est la liste des formes du verbe كتب." },
  ],
  matcher_phrase: [
    { name: "Motif", code: "PhraseMatcher(vocab, attr=\"LOWER\")", text: "Compare directement des suites de mots à votre liste, sans tenir compte des majuscules." },
  ],
  matcher_dependency: [
    { name: "Motif", code: "verbe (POS = VERB)  >  sujet (DEP = nsubj ou nsubj:pass)", text: "« > » veut dire « est la tête directe de ». Le motif suit l’arbre de dépendances : les deux mots peuvent être éloignés dans la phrase." },
  ],
  /* ---------- chapitre 3 */
  bow: [
    { name: "Sac de mots", math: r(i("d"), o("→"), p(fn("f", sub(i("t"), n(1)), comma, i("d")), comma, fn("f", sub(i("t"), n(2)), comma, i("d")), comma, o("…"), comma, fn("f", sub(i("t"), i("V")), comma, i("d")))),
      text: "f(t, d) : nombre de fois où le terme t apparaît dans le document d. V : taille du vocabulaire." },
    { name: "N-gram", math: r(p(sub(i("w"), i("i")), comma, sub(i("w"), r(i("i"), plus, n(1))), comma, o("…"), comma, sub(i("w"), r(i("i"), plus, i("n"), minus, n(1))))),
      text: "n mots qui se suivent. Un document de m mots contient m − n + 1 N-grams." },
  ],
  tfidf: [
    { name: "TF", math: r(fn("TF", td), eq, tfNorm), text: "Fréquence normalisée : le nombre d’occurrences de t, divisé par le nombre total de mots de d." },
    { name: "IDF", math: r(fn("IDF", i("t")), eq, i("log"), sp, frac(i("N"), sub(i("n"), i("t")))), text: "N : nombre de documents. nₜ : nombre de documents qui contiennent t. Logarithme en base 10, comme dans l’exemple du cours." },
    { name: "TF-IDF", math: r(t("TF-IDF"), p(td), eq, fn("TF", td), times, fn("IDF", i("t"))) },
    { name: "Dans scikit-learn", math: r(fn("IDF", i("t")), eq, i("ln"), sp, frac(r(i("N"), plus, n(1)), r(sub(i("n"), i("t")), plus, n(1))), plus, n(1)), text: "TF brute, puis chaque vecteur est divisé par sa norme." },
  ],
  skipgram: [
    { name: "But", math: r(i("P"), p(t("contexte"), bar, t("mot")), eq, softmax(r(both(i("v"), i("c"), T), sub(i("v"), i("m"))), r(both(i("v"), i("j"), T), sub(i("v"), i("m"))), i("j"))), text: "Le mot central m prédit chaque mot c de sa fenêtre." },
    { name: "Perte (negative sampling)", math: negative(sub(i("v"), i("m")), "c"), text: "σ : sigmoïde. On rapproche le vrai voisin, et on éloigne K = 5 mots tirés au hasard." },
  ],
  cbow: [
    { name: "Contexte", math: r(i("h"), eq, frac(n(1), i("C")), sum(r(i("c"), o("∈"), t("contexte"))), sub(i("v"), i("c"))), text: "La moyenne des vecteurs des C mots voisins prédit le mot central m." },
    { name: "Perte (negative sampling)", math: negative(i("h"), "m"), text: "σ : sigmoïde. On rapproche h du vrai mot central, et on l’éloigne de K = 5 mots tirés au hasard." },
  ],
  glove: [
    { name: "Perte", math: gloveLoss, text: "Xᵢⱼ : co-occurrences des mots i et j. Le produit des deux vecteurs doit approcher log Xᵢⱼ." },
    { name: "Pondération", math: r(fn("f", i("X")), eq, i("min"), p(n(1), comma, sup(p(frac(i("X"), sub(i("X"), t("max")))), i("α")))), text: "α = 0,75. Les paires rares comptent moins. Le vecteur final d’un mot est la somme de ses deux vecteurs." },
  ],
  fasttext: [
    { name: "Vecteur d’un mot", math: r(sub(i("v"), i("w")), eq, sum(r(i("g"), o("∈"), sub(i("G"), i("w")))), sub(i("z"), i("g"))), text: "G : les morceaux du mot (3 à 6 lettres), z : le vecteur d’un morceau. Un mot jamais vu a donc quand même un vecteur. gensim prend la moyenne au lieu de la somme : la direction du vecteur reste la même." },
    { name: "Entraînement", text: "Comme Skip-gram, avec ce vecteur à la place de celui du mot central." },
  ],
  word2vec_step: [
    { name: "Couche cachée", math: r(i("h"), eq, frac(n(1), i("C")), sum(i("c")), sub(i("W"), i("c"))), text: "Moyenne des lignes de W des C mots d’entrée. Avec Skip-gram, C = 1." },
    { name: "Scores", math: r(i("u"), eq, i("h"), times, sup(i("W"), o("′"))) },
    { name: "Softmax", math: r(sub(i("y"), i("i")), eq, softmax(sub(i("u"), i("i")), sub(i("u"), i("j")), i("j"))) },
    { name: "Perte", math: r(i("L"), eq, minus, sum(r(i("c"), o("∈"), t("cibles"))), i("log"), sp, sub(i("y"), i("c"))), text: "Entropie croisée, additionnée sur les mots à prédire." },
  ],
  cooccurrence: [
    { name: "Comptage", math: r(sub(i("X"), r(i("i"), i("j"))), eq, t("nombre de fois où j est dans la fenêtre de i")) },
    { name: "Probabilité", math: r(i("P"), p(i("j"), bar, i("i")), eq, frac(sub(i("X"), r(i("i"), i("j"))), sub(i("X"), i("i")))), text: "Xᵢ : somme de la ligne du mot i." },
    { name: "Perte de GloVe", math: gloveLoss, text: "La matrice X sert ensuite à apprendre les vecteurs w." },
  ],
  neighbours: [
    { name: "Score", math: r(fn("cos", i("u"), comma, i("v")), eq, cosine(i("u"), i("v"))), text: "On calcule le cosinus entre le mot choisi et tous les mots du vocabulaire, puis on garde les 8 plus élevés." },
  ],
  similarity: [
    { name: "Phrase", math: r(i("S"), eq, frac(n(1), r(bar, i("S"), bar)), sum(r(i("w"), o("∈"), i("S"))), sub(i("v"), i("w"))), text: "Moyenne des vecteurs des mots connus." },
    { name: "Cosinus", math: r(fn("sim", sub(i("S"), n(1)), comma, sub(i("S"), n(2))), eq, i("cos"), sp, i("θ"), eq, cosine(sub(i("S"), n(1)), sub(i("S"), n(2)))), text: "Proche de 1 : très semblables. Proche de 0 : peu de rapport. Proche de −1 : opposés." },
  ],
  /* ---------- chapitre 4 */
  sentiment: [
    { name: "Sortie commune", math: r(i("p"), eq, fn("σ", i("w"), dot, i("h"), plus, i("b"))), text: "h : le résumé de l’avis, calculé par le réseau. Positif si p > 0,5." },
    { name: "CNN", math: r(sub(i("c"), i("i")), eq, fn("ReLU", i("F"), dot, sub(i("x"), r(i("i"), o(":"), i("i"), plus, i("k"), minus, n(1))), plus, i("b")), comma, o("&#8195;"), hat(i("c")), eq, under(i("max"), i("i")), sp, sub(i("c"), i("i"))),
      text: "Un filtre F glisse sur k = 2, 3 ou 4 mots. On garde son score le plus élevé (1-max pooling). h réunit les 300 maxima." },
    { name: "RNN simple", math: r(sub(i("h"), i("t")), eq, fn("tanh", i("W"), sub(i("x"), i("t")), plus, i("U"), sub(i("h"), prev), plus, i("b"))), text: "L’état h passe d’un mot au suivant : c’est la mémoire." },
    { name: "LSTM, portes", math: [gate("f", "f"), gate("i", "i"), gate("o", "o")], text: "f : oubli, i : entrée, o : sortie. Une porte vaut entre 0 (fermée) et 1 (ouverte)." },
    { name: "LSTM, mémoire", math: [r(sub(i("c"), i("t")), eq, sub(i("f"), i("t")), had, sub(i("c"), prev), plus, sub(i("i"), i("t")), had, fn("tanh", i("W"), sub(i("x"), i("t")), plus, i("U"), sub(i("h"), prev), plus, i("b"))), r(sub(i("h"), i("t")), eq, sub(i("o"), i("t")), had, fn("tanh", sub(i("c"), i("t"))))] },
    { name: "GRU, portes", math: [gate("z", "z"), gate("r", "r")], text: "z : mise à jour, r : réinitialisation. Deux portes au lieu de trois, et pas de mémoire c séparée." },
    { name: "GRU, état", math: r(sub(i("h"), i("t")), eq, sub(i("z"), i("t")), had, sub(i("h"), prev), plus, p(n(1), minus, sub(i("z"), i("t"))), had, fn("tanh", i("W"), sub(i("x"), i("t")), plus, sub(i("r"), i("t")), had, p(i("U"), sub(i("h"), prev)), plus, i("b"))) },
  ],
  ner: [
    { name: "Bi-LSTM", math: r(sub(i("h"), i("t")), eq, o("["), arrow(sub(i("h"), i("t")), true), o(";"), arrow(sub(i("h"), i("t")), false), o("]"), comma, o("&#8195;"), sub(i("P"), i("t")), eq, i("W"), sub(i("h"), i("t")), plus, i("b")), text: "Lecture dans les deux sens. Pₜ : un score par étiquette pour le mot t." },
    { name: "Score d’une suite (CRF)", math: r(fn("s", i("X"), comma, i("y")), eq, sum(i("t")), p(sub(i("A"), r(sub(i("y"), prev), comma, sub(i("y"), i("t")))), plus, sub(i("P"), r(i("t"), comma, sub(i("y"), i("t")))))), text: "A : score du passage d’une étiquette à la suivante. Les passages impossibles, comme O → I-LOC, sont interdits." },
    { name: "Probabilité", math: r(i("P"), p(i("y"), bar, i("X")), eq, softmax(fn("s", i("X"), comma, i("y")), fn("s", i("X"), comma, sup(i("y"), o("′"))), sup(i("y"), o("′")))), text: "L’entraînement réduit −log P de la bonne suite." },
    { name: "Décodage", math: r(hat(i("y")), eq, under(i("argmax"), i("y")), sp, fn("s", i("X"), comma, i("y"))), text: "Trouvée par l’algorithme de Viterbi. Sans CRF, chaque mot choisit son étiquette seul." },
  ],
  generation: [
    { name: "État", math: r(sub(i("h"), i("t")), eq, fn("LSTM", sub(i("x"), i("t")), comma, sub(i("h"), prev)), comma, o("&#8195;"), i("u"), eq, i("W"), sub(i("h"), i("t")), plus, i("b")), text: "u : un score par mot du vocabulaire." },
    { name: "Mot suivant", math: r(fn("P", i("w")), eq, softmax(r(sub(i("u"), i("w")), o("/"), i("T")), r(sub(i("u"), i("j")), o("/"), i("T")), i("j"))), text: "T : la température. Le mot est tiré au sort selon P, puis il devient l’entrée suivante." },
  ],
  seq2seq: [
    { name: "Encodeur", math: r(sub(i("h"), i("t")), eq, fn("LSTM", sub(i("x"), i("t")), comma, sub(i("h"), prev)), comma, o("&#8195;"), i("c"), eq, sub(i("h"), i("n"))), text: "Le contexte c est l’état après le dernier des n mots anglais." },
    { name: "Décodeur", math: r(sub(i("s"), n(0)), eq, i("c"), comma, o("&#8195;"), sub(i("s"), i("t")), eq, fn("LSTM", sub(i("y"), prev), comma, sub(i("s"), prev))), text: "Il commence avec <s>, puis relit chaque mot qu’il vient d’écrire." },
    { name: "Mot écrit", math: r(sub(i("y"), i("t")), eq, i("argmax"), t(" softmax"), p(i("W"), sub(i("s"), i("t")), plus, i("b"))), text: "Le mot le plus probable, jusqu’à la marque de fin </s>." },
  ],
  /* ---------- bonus */
  summary: [
    { name: "Score d’une phrase", math: r(fn("score", i("s")), eq, frac(r(sum(r(i("t"), o("∈"), i("s"))), t("TF-IDF"), p(i("t"), comma, i("s"))), root(sub(i("n"), i("s")))), ), text: "Chaque phrase est traitée comme un document. nₛ : nombre de termes différents dans la phrase, pour ne pas toujours choisir les plus longues. Les phrases gardées restent dans l’ordre du texte." },
  ],
  spam: [
    { name: "Décision (SVM linéaire)", math: r(fn("score", i("x")), eq, sum(i("t")), sub(i("w"), i("t")), sub(i("x"), i("t")), plus, i("b")), text: "x : vecteur TF-IDF du message, w : poids appris pour chaque terme. Spam si le score est positif. Le tableau du résultat montre chaque produit wₜ xₜ." },
    { name: "K-Fold", math: r(t("F1 moyen"), eq, frac(n(1), i("k")), sum(r(i("j"), eq, n(1)), i("k")), sub(t("F1"), i("j"))), text: "k = 5 : chaque partie du train sert une fois de validation." },
  ],
  /* ---------- résultats */
  metrics: [
    { name: "Exactitude", math: frac(r(i("VP"), plus, i("VN")), t("total")), text: "VP et VN : vrais positifs et vrais négatifs." },
    { name: "Précision et rappel", math: r(i("P"), eq, frac(i("VP"), r(i("VP"), plus, i("FP"))), comma, o("&#8195;"), i("R"), eq, frac(i("VP"), r(i("VP"), plus, i("FN")))), text: "FP : fausses alertes. FN : cas manqués." },
    { name: "F1", math: r(i("F1"), eq, frac(r(n(2), times, i("P"), times, i("R")), r(i("P"), plus, i("R")))) },
    { name: "Perplexité", math: r(i("PP"), eq, i("exp"), p(minus, frac(n(1), i("N")), sum(i("t")), i("ln"), sp, i("P"), p(sub(i("w"), i("t")), bar, t("mots précédents")))), text: "Pour la génération. Plus elle est basse, mieux c’est." },
    { name: "BLEU", math: r(i("BLEU"), eq, i("BP"), times, i("exp"), p(frac(n(1), n(4)), sum(r(i("n"), eq, n(1)), n(4)), i("ln"), sp, sub(i("p"), i("n")))), text: "pₙ : part des N-grams de la traduction présents dans une référence. BP pénalise les phrases trop courtes. Multiplié par 100." },
  ],
} satisfies Record<string, Line[]>;

export type MethodId = keyof typeof METHODS;

/** Formule ou méthode principale d'une notion, visible avant tout calcul. */
export function Method({ id, title }: { id: MethodId; title?: string }) {
  const lines: Line[] = METHODS[id];
  return (
    <div className="method" role="group" aria-label={title ?? "Méthode"}>
      <p className="method-title">{title ?? (lines.some((l) => l.math) ? "Formule et méthode" : "Méthode")}</p>
      <dl>
        {lines.map((l) => (
          <div key={l.name}>
            <dt>{l.name}</dt>
            <dd>
              {[l.math ?? []].flat().map((m) => <span key={m} className="formula" dangerouslySetInnerHTML={{ __html: `<math display="block">${m}</math>` }} />)}
              {l.code && <pre>{l.code}</pre>}
              {l.text && <p>{l.text}</p>}
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
