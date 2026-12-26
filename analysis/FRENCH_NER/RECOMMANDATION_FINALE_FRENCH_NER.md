# Recommandation finale — datasets NER français

**Projet :** PDF NLP Assistant  
**Date :** 2026-12-11  
**Périmètre :** FrenchNER 4 Entities, AdminSet-NER, Europeana Newspapers NER

## Verdict

**AdminSet-NER est le choix prioritaire** pour le PDF NLP Assistant (7,05/10).  
**FrenchNER 4 Entities est un complément généraliste** (5,80/10), pas une base métier.  
**Europeana Newspapers NER est non évalué** : aucun fichier local.

| Rang | Dataset | Note /10 | Rôle recommandé |
|---|---|---|---|
| 1 | AdminSet-NER | 7,05 | Référence métier, évaluation page-aware, fine-tuning few-shot |
| 2 | FrenchNER 4 Entities | 5,80 | Robustesse hors domaine, complément généraliste |
| 3 | Europeana Newspapers NER | Non évalué | À acquérir et auditer si besoin |

## Pourquoi AdminSet-NER d'abord

- **Adéquation domaine :** 73,0 % des lignes contiennent du vocabulaire administratif, 44,6–49,4 % du juridique ; les documents sont des PDF administratifs natifs.
- **Structure PDF :** 19,8–25,9 % des lignes conservent des marqueurs de page, utiles pour citer une page dans un assistant documentaire.
- **Schéma propre :** BIO explicite, 0 erreur malformée, ORG dominant (39,1 % des spans, 45,3 % des tokens étiquetés).
- **Volume suffisant pour évaluer et fine-tuner en few-shot**, mais pas pour entraîner from scratch : 814 documents, 52 981 tokens.

## Pourquoi FrenchNER ne doit pas être la base principale

- **Train absent localement :** 328 757 lignes et 9 060 165 tokens manquants, soit 86,39 % des tokens officiels.
- **Schéma plat 0–4 :** conversion BIO nécessaire, fusion des entités adjacentes de même type.
- **Dominé par LOC/PER, ORG rare :** 7,0 % des spans seulement, alors que les organisations sont centrales pour l'administratif.
- **Pas de structure PDF/page**, vocabulaire administratif faible (14 % des lignes).
- **Licences amont hétérogènes :** MultiNERD NC-SA, PII/MultiCoNER/WikiNER sans licence déclarée.
- **Fuites résiduelles :** 61 textes normalisés partagés entre validation et test.

## Plan d'action recommandé

1. **Constituer un jeu de référence métier** : 85 lignes de test AdminSet + échantillon stratifié du train+validation ; ajouter quelques PDF réels du projet annotés manuellement.
2. **Nettoyer AdminSet avant entraînement** : supprimer ou isoler les marqueurs `< page > N < / page >`, retirer la ponctuation finale des spans, harmoniser les apostrophes, normaliser les en-têtes/pieds de page.
3. **Fine-tuner un modèle français pré-entraîné** (CamemBERT ou FlauBERT) avec un split honnête : ne pas utiliser les 729 lignes comme train et les 85 comme test sans vérifier que les documents sont disjoints.
4. **Utiliser FrenchNER comme test hors domaine** : mesurer la dégradation sur Wikipedia/actualité, puis sur des PDF administratifs, pour identifier les lacunes de généralisation.
5. **Ajouter une couche PDF** : extraction de la mise en page, détection des pages, des tableaux, des en-têtes, des césures ; conservation des coordonnées pour la citation.
6. **Réaliser une revue juridique** avant toute diffusion : AdminSet est NC-SA ; FrenchNER agrège des sources non commerciales ou non déclarées.

## Ce qu'il ne faut pas conclure

- AdminSet n'est **pas** un dataset « complet » : 814 documents, c'est trop peu pour couvrir la variété des PDF administratifs français.
- FrenchNER n'est **pas** inutilisable : c'est un bon corpus généraliste, mais il ne répond pas seul au besoin métier.
- Europeana n'est **pas** mauvais : il est absent, donc non évalué. Aucune conclusion de qualité ne peut être tirée.
- Les notes /10 sont un outil de décision **pondéré pour ce projet**, pas une vérité universelle.

## Décision synthétique

> **Adopter AdminSet-NER comme dataset de référence métier, compléter par FrenchNER pour la couverture générale, et lancer une annotation active sur les PDF réels. Ne pas entraîner from scratch ; fine-tuner un modèle français pré-entraîné. Traiter la licence et le nettoyage des artefacts PDF avant toute mise en production.**
