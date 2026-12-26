# MODEL_RESOURCE_REQUIREMENTS
## PDF NLP Assistant — besoins matériels des modèles candidats

**Date :** 12/12/2026
**Statut :** aucune mesure de latence ni de débit n'a été faite (interdit dans cette phase). Les valeurs de RAM/VRAM sont des **estimations calculées** à partir du nombre de paramètres, pas des mesures.

---

## 1. Matériel réellement disponible (mesuré)

| Élément | Valeur mesurée |
|---|---|
| Système d'exploitation | Windows 11 (10.0.28000) |
| Architecture | AMD64 |
| CPU | Intel, 8 processeurs logiques (Family 6 Model 142) |
| RAM totale | **15,81 Go** |
| RAM disponible au moment de l'inspection | 9,84 Go |
| GPU | **Aucun GPU NVIDIA détecté** (`nvidia-smi` absent) |
| VRAM | 0 Go |
| CUDA | Non disponible (torch installé = `2.15.0+cpu`) |
| Disque C: libre | **106,69 Go** (sur 237,29 Go) |
| Python | 3.12.10 |

**Bibliothèques présentes :** torch 2.15.0+cpu, torchvision 0.29.2+cpu, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.2, pyarrow 26.0.1, pypdf 7.3.1.
**Absentes :** transformers, datasets, tokenizers, sentence-transformers, spaCy, Stanza, gensim, PyMuPDF, pdfplumber, pytesseract, EasyOCR, PaddleOCR, docTR, Docling, onnxruntime, whisper, torchaudio.

---

## 2. Les trois scénarios d'exécution

### Scénario A — CPU local (disponible immédiatement)
- 8 cœurs, 15,81 Go de RAM, pas de GPU.
- Convient à : entraînements de démonstration sur de petits modèles (≤ 30 M paramètres), inférence de modèles ≤ 600 M en fp32 avec batch 1.
- Limites : pas de fp16 efficace sur CPU (bfloat16 supporté seulement si le CPU le permet, Non vérifié) ; les modèles > 1 B sont lents et risquent de saturer la RAM.
- Quantification : int8 dynamique via PyTorch (`torch.quantization`/`torchao`, Non vérifié) peut diviser la mémoire par ~2 pour l'inférence.

### Scénario B — GPU local
- **Non disponible.** Aucun GPU NVIDIA. Une carte externe ou un autre poste serait nécessaire (Non vérifié).

### Scénario C — Google Colab GPU
- T4 16 Go (offre gratuite) ou A100 40 Go (offre payante) : **Non vérifié** (non inspecté dans cette phase, aucun accès).
- Convient au fine-tuning de modèles ≤ 600 M avec fp16 et accumulation de gradient.
- Contraintes : quotas de temps, sessions interrompues, espace disque limité, transfert des datasets nécessaire.

---

## 3. Estimation par famille de modèles

**Formule utilisée :** poids fp32 = paramètres × 4 octets ; fp16 = × 2. Overhead d'inférence estimé +30 % ; fine-tuning AdamW mixed precision estimé ~4× les poids + activations. Ces chiffres sont des **estimations arithmétiques**, pas des mesures.

| Modèle | Paramètres | Poids fp32 | Poids fp16 | RAM inférence (est.) | VRAM inférence (est.) | Fine-tuning CPU | Fine-tuning GPU |
|---|---:|---:|---:|---:|---:|---|---|
| MiniLM multilingual | 118 M (vérifié) | ~0,47 Go | ~0,24 Go | ~1 Go | ~1 Go | Oui (lent) | Oui (T4 confortable) |
| CAMeLBERT-MSA / CamemBERT | ~110 M (archi BERT-base) | ~0,44 Go | ~0,22 Go | ~1 Go | ~1 Go | Oui (lent) | Oui |
| AraBERTv02 | 136 M (vérifié) | ~0,54 Go | ~0,27 Go | ~1,2 Go | ~1,2 Go | Oui (lent) | Oui |
| mBERT / XLM-R-base | ~178 M / ~278 M (Non vérifié) | ~0,7 / ~1,1 Go | ~0,36 / ~0,56 Go | ~1,5-2,5 Go | ~1,5-2,5 Go | Difficile | Oui |
| Whisper-small | 244 M (vérifié) | ~0,98 Go | ~0,49 Go | ~2 Go | ~2 Go | Non (audio lourd) | Oui |
| mT5-small | 300 M (vérifié) | ~1,2 Go | ~0,6 Go | ~2,5 Go | ~2,5 Go | Difficile | Oui |
| XLS-R-300m | 300 M (vérifié) | ~1,2 Go | ~0,6 Go | ~2,5 Go | ~2,5 Go | Non | Oui |
| BART-large-CNN | ~400 M (vérifié) | ~1,6 Go | ~0,8 Go | ~3 Go | ~3 Go | Non | Oui |
| mT5-base | ~580 M (Non vérifié) | ~2,3 Go | ~1,2 Go | ~4 Go | ~4 Go | Non | Oui |
| e5-large | 560 M (vérifié) | ~2,2 Go | ~1,1 Go | ~4 Go | ~4 Go | Non | Oui |
| bge-m3 | 569 M (vérifié) | ~2,3 Go | ~1,1 Go | ~4 Go | ~4 Go | Non | Oui |
| NLLB-600M | 600 M (vérifié) | ~2,4 Go | ~1,2 Go | ~4,5 Go | ~4,5 Go | Non | Oui |
| mBART-50 | ~611 M (Non vérifié) | ~2,4 Go | ~1,2 Go | ~4,5 Go | ~4,5 Go | Non | Oui |
| Whisper-medium | ~769 M (Non vérifié) | ~3,1 Go | ~1,5 Go | ~5 Go | ~5 Go | Non | Oui (T4 serré) |
| MMS ASR | ~1 B (Non vérifié) | ~4 Go | ~2 Go | ~6 Go | ~6 Go | Non | Difficile sur T4 |
| Granite-Docling-VLM | 258 M (vérifié) | ~1 Go | ~0,5 Go | ~2 Go | ~2 Go | Difficile | Oui |

**Lecture pour la machine actuelle (15,81 Go RAM, CPU) :** tous les modèles jusqu'à ~600 M en inférence fp32 tiennent en RAM (4-5 Go), mais un seul à la fois avec les bibliothèques et le système. Les modèles ≥ 1 B sont possibles en théorie mais déconseillés. Le fine-tuning local est réservé aux modèles ≤ 300 M et sera très lent.

---

## 4. Stockage

| Élément | Taille mesurée |
|---|---|
| Datasets | 27,620 Go |
| Disque libre | 106,69 Go |
| Poids des modèles à télécharger plus tard (est.) | ~10-25 Go si toute la sélection est récupérée (calcul à partir des tailles fp32) |
| Marge | Suffisante |

## 5. Traitement par batch

- Oui pour tous les modèles Transformer (tokenisation batchée), limité par la mémoire.
- Sur CPU : batch 1-8 selon la longueur.
- Sur T4 16 Go : batch 4-16 en fp16 pour les modèles ≤ 600 M.

## 6. Quantification

| Format | Gain mémoire | Compatibilité |
|---|---|---|
| fp16 | ÷2 | GPU (T4) ; CPU partiel |
| int8 dynamique | ~÷2 à ÷4 | CPU inférence |
| 4-bit (bitsandbytes / GGUF) | ~÷4 | GPU / llama.cpp (Non vérifié pour ces modèles) |

## 7. Recommandation matérielle

1. **Phase actuelle (CPU seulement) :** expériences classiques (sklearn), petits modèles académiques, inférence bge-m3/MiniLM/Whisper-small une tâche à la fois.
2. **Pour les Transformers et l'ASR :** utiliser Colab T4 16 Go (scénario C).
3. **Pour un confort durable :** un GPU ≥ 8 Go VRAM serait un minimum ; ≥ 16 Go pour le fine-tuning des modèles 600 M.

## 8. Non vérifié

- Vitesse réelle, latence, RTF, temps d'entraînement : aucune mesure autorisée dans cette phase.
- Support bfloat16 du CPU : Non vérifié.
- Offre Colab actuelle : Non vérifié.
