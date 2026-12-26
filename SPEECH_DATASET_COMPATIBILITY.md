# aCompatibilité des corpus parole avec les modèles

## Résumé des ressources locales

Les trois corpus audio prioritaires sont présents localement et ont été lus en mode sans extraction. Toutes les durées ci-dessous sont dérivées des fichiers disponibles; pour DVOICE elles proviennent de la somme des colonnes `duration` en secondes des CSV, pas d'une réinterprétation audio.

| Corpus / version observée | Splits et effectifs | Audio et champs de supervision | Licence publiée / réserve |
|---|---|---|---|
| FLEURS, copie Parquet sous `DATASETS\Speech\FLEURS` | 10 628 lignes : arabe `ar_eg` 2 827 (2 104/295/428), anglais `en_us` 3 643 (2 602/394/647), français `fr_fr` 4 158 (3 193/289/676), dans l'ordre train/validation/test | WAV embarqués, mono 16 kHz, IEEE float32; `num_samples`, `transcription`, `raw_transcription`, `gender`, `lang_id`; aucun speaker ID dans la ligne locale; durée totale ≈31,61 h | CC BY 4.0 sur la carte officielle; la révision locale n'est pas documentée |
| LibriSpeech OpenSLR SLR12, trois archives `clean` | train-clean-100 : 28 539 segments / 251 locuteurs / 100,5909 h; dev-clean : 2 703 / 40 / 5,3878 h; test-clean : 2 620 / 40 / 5,4035 h | FLAC 16 kHz, mono, PCM 16 bits; fichiers `*.trans.txt`; speaker ID et chapter ID dans l'arborescence des membres tar; total 33 862 segments / 111,3822 h | CC BY 4.0 sur OpenSLR; les variantes `other`, `train-clean-360` et `train-other-500` ne sont pas présentes |
| DVOICE v2.0 Darija, archive `v2.0.darija.tar.gz` | `train.csv` : 6 827; `dev.csv` : 2 252; `test.csv` : 2 267; fichiers délimités par tabulations, total 11 346 références audio | 13 686 WAV présents, tous mono 16 kHz; 2 281 PCM 16 bits et 11 405 IEEE float32; colonnes `wav`, `words`, `duration`; pas de speaker ID; somme des durées ≈10,9967 h | La carte HF figée consultée annonce CC BY 4.0 et cite Zenodo 6342622. Archive locale sans manifeste permettant de confirmer sa révision |

La carte FLEURS décrit 102 langues et environ 10 heures de supervision par langue, avec des locuteurs de train différents de validation/test. La copie locale ne contient que trois configurations, identifiables aux codes `ar_eg`, `en_us`, `fr_fr`. Le `gender` n'est pas un substitut à un identifiant de locuteur.

### Blocage critique des splits DVOICE

Les 11 346 chemins WAV référencés par les CSV existent dans l'archive. 2 340 autres WAV n'ont aucune ligne de supervision. Après retrait des préfixes d'augmentation (`clipping-`, `frequency_dropout-`, `time_dropout-`, `speed_perturbation-`), les IDs sources se chevauchent :

| Intersection d'IDs de base | Nombre |
|---|---:|
| train ∩ dev | 1 225 |
| train ∩ test | 1 268 |
| dev ∩ test | 794 |
| Présents dans les trois splits | 772 |

Ces comptes sont reproductibles depuis les colonnes `wav` et les noms de membres de l'archive; ils ne correspondent pas aux chiffres historiques contradictoires consignés ailleurs dans le projet. Ne pas publier de WER de test DVOICE comme estimation indépendante avant regroupement par ID source et nouveau split. Préserver l'archive originale; toute construction d'un manifeste réconcilié doit être un dérivé séparé.

## Matrice corpus × modèles parole

| Corpus | Whisper small (local) | MMS-ASR (poids absents) | SpeechT5 TTS (poids absents) | MMS-TTS ar/fr/en (cache local) |
|---|---|---|---|---|
| FLEURS ar_eg / en_us / fr_fr | **Meilleur benchmark local immédiat** : texte de référence et splits; aucune adaptation nécessaire pour un baseline | Audio 16 kHz conforme; nécessite poids et adaptateur linguistique; vérifier la licence non commerciale | Les transcriptions donnent des textes de démonstration; audio FLEURS ne constitue pas un target TTS de même locuteur | Texte réutilisable en entrée TTS; le WAV associé n'est pas une cible acoustique alignée au modèle |
| LibriSpeech clean | **Évaluation anglaise propre**; utiliser les transcriptions et préserver train/dev/test | Format compatible après acquisition du modèle; aucune raison de fine-tuner avant benchmark Whisper | Couples parole/texte et IDs locuteurs utiles à une étude de TTS anglais, mais ce n'est pas LibriTTS et les speaker embeddings/vocoders requis ne sont pas présents | Pas de checkpoint TTS anglais compatible dans cette famille; le modèle MMS-TTS anglais n'est pas une substitution de SpeechT5 |
| DVOICE v2.0 Darija | Test exploratoire possible seulement après séparation par ID source; Whisper ne garantit pas la qualité Darija | L'alias `ary`/Darija et son adaptateur exact ne sont pas vérifiés; adapter générique arabe ne suffit pas | Non adapté à Darija; aucun couple texte/speaker embedding préparé | `mms-tts-ara` synthétise l'arabe général, pas une voix Darija validée; ne pas étiqueter la fonctionnalité « Darija » |

## Compatibilité des modèles, chemins et licences

### Whisper small

- Poids locaux : `storage\models\whisper-small\model.bin` (483 546 902 octets), `tokenizer.json` (2 203 239), `vocabulary.txt` (459 861) et `config.json` (2 370). Conversion FP16 CTranslate2 de `openai/whisper-small`, utilisable par `faster-whisper`; le runtime du projet déclare CPU `int8`.
- L'adaptateur de projet identifie `Systran/faster-whisper-small`. La carte Systran confirme la conversion CTranslate2 de l'original OpenAI. Le registre local laisse la licence non vérifiée à cause d'une contradiction entre métadonnées de carte et dépôt source; ne pas effacer ce blocage par supposition.
- Les rapports existants documentent des tests antérieurs de chargement, API, audio et intégration (22 catégories focalisées). Ils ne sont pas un retest de cette mission; aucune nouvelle WER/CER n'a été calculée.
- Sources : [conversion Systran](https://huggingface.co/Systran/faster-whisper-small), [carte OpenAI Whisper](https://huggingface.co/openai/whisper-small).

### MMS-ASR

- `facebook/mms-1b-all` est un checkpoint wav2vec2 de 1 milliard de paramètres avec adaptateurs linguistiques pour plus de 1 100 langues annoncées. Le modèle exige de l'audio rééchantillonné à 16 kHz et un adaptateur adapté à la langue.
- Aucun poids MMS-ASR n'a été trouvé dans `storage\models` ou le cache HF. Le registre estime environ 4 000 MB de poids et 5 200 MB de mémoire, mais ces chiffres sont déclaratifs; le modèle est enregistré CUDA-only et le système n'a pas de CUDA/NVIDIA.
- Licence affichée : CC BY-NC-4.0. La présence de `ar`, `fr`, `en` dans la liste de langues ne vérifie pas l'adaptateur de Darija `ary`; aucun poids/adaptateur n'est local.
- Source : [carte MMS-1B-all](https://huggingface.co/facebook/mms-1b-all).

### SpeechT5 TTS

- Checkpoint `microsoft/speecht5_tts` non local; le vocoder et les embeddings locuteur nécessaires au pipeline ne sont pas disponibles dans les emplacements inspectés.
- Le checkpoint officiel est entraîné pour la synthèse anglaise sur LibriTTS et sa carte indique MIT. Il ne justifie pas une capacité arabe/française. Les données LibriSpeech fournissent des transcriptions, speakers et segments alignés, mais pas les auxiliaires/format de fine-tuning du modèle; FLEURS et DVOICE n'ont pas de speaker ID local.
- Pour une adaptation ultérieure, il faudrait des cibles texte-audio propres, des locuteurs cohérents, des embeddings locuteur et une validation par locuteur; l'entraînement CPU n'est pas recommandé comme étape exploratoire.
- Source : [carte Microsoft SpeechT5 TTS](https://huggingface.co/microsoft/speecht5_tts).

### MMS-TTS arabe, français et anglais

- Poids existants dans `C:\Users\USER\.cache\huggingface\hub\models--facebook--mms-tts-{ara,eng,fra}` : modèles VITS de 145 228 280 octets (ara), 145 227 512 (eng) et 145 232 120 (fra), soit 435 687 912 octets de poids, plus configs/tokenizers.
- Les cartes officielles indiquent CC BY-NC-4.0. Le runtime utilise les IDs `mms-tts-ara`, `mms-tts-fra`, `mms-tts-eng`; ces variantes n'impliquent pas une prise en charge du dialecte marocain. Aucun entraînement nécessaire à l'inférence simple.
- La documentation antérieure du projet indique des générations réelles et 22/22 catégories de test focalisées; cette mission n'a pas relancé les tests. Les conditions non commerciales demeurent un blocage pour tout usage commercial.
- Sources : [MMS-TTS arabe](https://huggingface.co/facebook/mms-tts-ara), [français](https://huggingface.co/facebook/mms-tts-fra), [anglais](https://huggingface.co/facebook/mms-tts-eng).

## Protocole de réutilisation recommandé

1. Sans toucher aux corpus, comparer Whisper à la référence sur FLEURS validation puis test, et LibriSpeech dev puis test. Reporter séparément les résultats par langue/split; calculer WER/CER selon une normalisation explicitée.
2. Pour DVOICE, d'abord produire hors de l'archive un manifeste des IDs sources, distinguer originaux et augmentations, puis construire un split groupé sans source commune. Sans cette étape, ne pas utiliser le test pour des conclusions comparatives.
3. Pour TTS, tester seulement les modèles locaux avec des phrases textuelles; rapporter intelligibilité via ASR comme proxy, durée/audio valide et écoute humaine. Ne pas calculer une métrique de similarité acoustique FLEURS/DVOICE sans locuteur cible aligné.
4. Aucun téléchargement, entraînement ou extraction n'a été fait ici. Les tests de compatibilité décrits sont des constats statiques de formats et chemins, sauf les tests antérieurs explicitement étiquetés comme tels.
