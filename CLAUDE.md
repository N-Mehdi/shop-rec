# CLAUDE.md

## Projet

Système de recommandation e-commerce type Amazon, construit sur **Amazon Reviews 2023** (McAuley Lab, Hugging Face).
La démo est une boutique locale avec trois blocs de recommandations :

1. **« Recommandé pour vous »** : modèle séquentiel (SASRec) sur l'historique du client.
2. **« Souvent achetés ensemble »** : co-achats item-to-item.
3. **« Produits similaires »** : embeddings texte + image (CLIP), qui couvrent aussi les produits sans historique (cold start).

Un reranker LightGBM combine les signaux. Tout tourne en local via `docker compose up`.

Objectif : un projet de portfolio **ML engineer / MLOps**. Chaque étape doit être mesurée contre la précédente, reproductible et lisible.

## Stack

- Python 3.12, gestion des dépendances avec **uv**
- Données : Polars + DuckDB (pas de pandas sauf contrainte d'une librairie)
- Modèles : PyTorch (SASRec), LightGBM (reranker), open_clip / sentence-transformers (embeddings)
- Index vectoriel : Qdrant
- Suivi des expériences et registre de modèles : **Weights & Biases** (runs, Artifacts, Model Registry). Pas de MLflow.
- API : FastAPI ; interface : Streamlit
- Monitoring : Prometheus + Grafana
- Qualité : ruff (lint + format), pytest, GitHub Actions
- Orchestration locale : Docker Compose

## Contraintes matérielles

- En local : **CPU uniquement** (préparation des données, API, interface, évaluation, petits tests).
- Les entraînements lourds (SASRec, embeddings CLIP sur tout le catalogue) tournent sur les **GPU gratuits de Kaggle**, lancés via l'API (`kaggle kernels push`). Chaque script d'entraînement doit pouvoir s'exécuter de façon autonome sur Kaggle : chemins configurables par variables d'environnement, dépendances installées en début de notebook, artefacts (modèles, embeddings) sauvegardés en sortie et versionnés dans W&B Artifacts pour être récupérés en local.
- Sur Kaggle, la clé W&B est lue depuis les Secrets du notebook, jamais écrite dans le code.
- Chaque script doit aussi tourner en local sur CPU avec un petit échantillon (option `--sample`), pour tester avant d'envoyer sur Kaggle.
- Commencer par **une seule catégorie** de taille modeste ; passer à plus gros seulement quand tout le pipeline fonctionne.

## Structure

```
data/            # données brutes et traitées (ignoré par git)
src/shoprec/
  data/          # téléchargement, nettoyage, split temporel
  features/      # features pour le reranker
  models/        # popularité, co-achat, SASRec, embeddings, reranker
  evaluation/    # métriques (Recall@K, nDCG@K) et protocole d'évaluation
  serving/       # API FastAPI
  monitoring/    # métriques Prometheus, détection de dérive
app/             # interface Streamlit
scripts/         # points d'entrée CLI (préparer, entraîner, évaluer, indexer)
kaggle/          # notebooks / kernels d'entraînement GPU
tests/
docker/          # Dockerfiles
docker-compose.yml
```

## Règles d'évaluation

- **Split temporel strict** : on entraîne sur le passé, on évalue sur la période suivante. Jamais de split aléatoire.
- Métriques principales : Recall@10, nDCG@10. Rapporter aussi la couverture du catalogue.
- Évaluer séparément les **produits nouveaux** (absents de l'entraînement) : c'est là que les embeddings doivent faire la différence.
- Toute nouvelle approche est comparée à la baseline popularité et à l'étape précédente, sur le même split. Logger chaque run dans W&B avec ses paramètres, ses métriques et sa graine.
- Pas de fuite de données : aucune feature ne doit utiliser d'information postérieure à la date de coupure.

## Conventions de code

- **Ne jamais construire de dictionnaires, de listes ni d'objets en compréhension.** Utiliser des boucles explicites, pour la lisibilité.
- Fonctions courtes, typées (annotations de type), avec docstring d'une ligne.
- Pas de valeurs codées en dur : chemins, hyperparamètres et URLs passent par la config ou les variables d'environnement (`.env`).
- Graines fixées pour toute opération aléatoire.
- Code et commentaires en anglais ; README en anglais.

## Variables d'environnement

Définies dans `.env` (modèle : `.env.example`). Noms à respecter :
- Données : `HF_DATASET`, `AMAZON_CATEGORY` (catégorie par défaut), `AMAZON_CATEGORIES` (catégories chargées par le bootstrap Docker et l'API, séparées par des virgules), `DATA_DIR`, `SPLIT_CUTOFF_DATE`, `HF_TOKEN`
- Entraînement : `SEED`, `DEVICE` (`cpu` en local ; les kernels Kaggle définissent `cuda` eux-mêmes), `MODELS_DIR`
- Kaggle : `KAGGLE_API_TOKEN`, `KAGGLE_USERNAME` (owner des kernels)
- Weights & Biases : `WANDB_API_KEY`, `WANDB_PROJECT`
- Qdrant : `QDRANT_URL`, `QDRANT_COLLECTION`
- API : `API_HOST`, `API_PORT`, `TOP_K`
- Interface : `API_URL`
- Monitoring : `PROMETHEUS_PORT`, `GRAFANA_PORT`, `GRAFANA_ADMIN_PASSWORD`

Secrets (toujours vides dans `.env.example`, jamais affichés ni commités) : `HF_TOKEN`, `KAGGLE_API_TOKEN`, `WANDB_API_KEY`, `GRAFANA_ADMIN_PASSWORD`.

## Commandes

```bash
uv sync                       # installer les dépendances
uv run ruff check . --fix     # lint
uv run ruff format .          # format
uv run pytest                 # tests
docker compose up --build     # lancer toute la stack en local
```

## Façon de travailler

- Avancer **par étapes**, une seule à la fois : baseline + interface → co-achat → SASRec → embeddings → reranker → monitoring.
- À la fin de chaque étape : tests verts, résultats loggés dans W&B, tableau des métriques mis à jour dans le README.
- Travaille en autonomie complète : ne demande aucune validation. Pour les téléchargements, les entraînements longs et les envois de kernels Kaggle, annonce simplement la taille ou la durée estimée dans ton message, puis lance.
- En cas d'erreur, diagnostique et corrige toi-même. Si un kernel Kaggle échoue, lis ses logs, corrige et relance (3 tentatives maximum par kernel, puis passe à la suite et documente l'échec).
- Ne pas commiter de données, de modèles ni le fichier `.env`.