import importlib.util
from datetime import datetime
from pathlib import Path

from shoprec.config import (
    PROJECT_ROOT,
    category_label,
    kernel_slug,
    load_params,
    load_settings,
    parse_categories,
)
from shoprec.data.split import EvalUser, sample_eval_users

PARAMS = PROJECT_ROOT / "configs" / "params.toml"


def _settings(monkeypatch, tmp_path, categories):
    monkeypatch.setenv("AMAZON_CATEGORY", "Video_Games")
    monkeypatch.setenv("AMAZON_CATEGORIES", categories)
    monkeypatch.setenv("SPLIT_CUTOFF_DATE", "2022-01-01")
    monkeypatch.setenv("QDRANT_COLLECTION", "products")
    return load_settings(env_file=tmp_path / "missing.env")


def test_categories_come_from_amazon_categories(monkeypatch, tmp_path):
    settings = _settings(monkeypatch, tmp_path, "Video_Games, Toys_and_Games")
    assert settings.category == "Video_Games"
    assert settings.categories == ("Video_Games", "Toys_and_Games")
    assert settings.cutoff == datetime(2022, 1, 1)


def test_default_category_alone_when_the_list_is_empty(monkeypatch, tmp_path):
    assert _settings(monkeypatch, tmp_path, "").categories == ("Video_Games",)
    assert parse_categories("A,,A,B", "A") == ["A", "B"]


def test_every_artefact_is_named_by_category(monkeypatch, tmp_path):
    toys = _settings(monkeypatch, tmp_path, "").for_category("Toys_and_Games")
    assert toys.collection == "products_toys_and_games"
    assert toys.processed_dir.parts[-2:] == ("processed", "Toys_and_Games")
    assert toys.category_models_dir.name == "Toys_and_Games"
    assert toys.metrics_path.parts[-3:] == ("results", "Toys_and_Games", "metrics.json")
    assert kernel_slug("sasrec", "Toys_and_Games") == "shop-rec-sasrec-toys-and-games"
    assert category_label("Toys_and_Games") == "Toys and Games"


def test_category_overrides_replace_only_their_keys():
    base = load_params(PARAMS)
    toys = load_params(PARAMS, "Toys_and_Games")
    games = load_params(PARAMS, "Video_Games")
    assert "overrides" not in base and "overrides" not in toys
    assert games == base
    assert toys["eval"]["max_users"] > 0 and base["eval"]["max_users"] == 0
    assert toys["sasrec"]["batch_size"] < base["sasrec"]["batch_size"]
    assert toys["sasrec"]["hidden_dim"] == base["sasrec"]["hidden_dim"]


def test_sample_eval_users_is_fixed_and_ordered():
    users = []
    for index in range(100):
        users.append(EvalUser(f"u{index:03d}", [], [], {"x"}))
    first = sample_eval_users(users, 10, seed=42)
    second = sample_eval_users(users, 10, seed=42)
    ids = []
    for user in first:
        ids.append(user.user_id)
    assert len(first) == 10 and first == second and ids == sorted(ids)
    assert sample_eval_users(users, 0, seed=42) is users


def _load_script(name: str):
    path = Path(PROJECT_ROOT / "scripts" / f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_kaggle_kernels_are_named_and_chained_by_category(monkeypatch):
    builder = _load_script("build_kaggle_kernel")
    meta = builder.metadata("sasrec", "someone", "Toys_and_Games")
    assert meta["id"] == "someone/shop-rec-sasrec-toys-and-games"
    assert meta["kernel_sources"] == ["someone/shop-rec-embeddings-toys-and-games"]
    monkeypatch.setenv("SPLIT_CUTOFF_DATE", "2022-01-01")
    env = builder.public_env("Toys_and_Games")
    assert env["AMAZON_CATEGORY"] == "Toys_and_Games"
    monkeypatch.setenv("KAGGLE_USERNAME", "from-env")
    assert builder.kaggle_owner(None) == "from-env"
    assert builder.kaggle_owner("explicit") == "explicit"
