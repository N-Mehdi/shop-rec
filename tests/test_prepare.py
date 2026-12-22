import json

from shoprec.data.download import raw_filenames
from shoprec.data.prepare import load_interactions, load_items, parse_meta_record


def test_parse_meta_prefers_main_image_and_parses_price():
    record = {
        "parent_asin": "P1",
        "title": "Soap",
        "description": ["Gentle", "soap"],
        "features": [],
        "price": "$1,234.50",
        "images": [
            {"variant": "PT01", "large": "pt.jpg", "thumb": "pt_t.jpg", "hi_res": None},
            {"variant": "MAIN", "large": "main.jpg", "thumb": "main_t.jpg", "hi_res": None},
        ],
        "average_rating": 4.5,
    }
    parsed = parse_meta_record(record)
    assert parsed["price"] == 1234.5
    assert parsed["image_url"] == "main.jpg"
    assert parsed["description"] == "Gentle soap"
    assert "average_rating" not in parsed  # aggregate over all time: would leak the future


def test_parse_meta_handles_missing_fields():
    parsed = parse_meta_record({"parent_asin": "P2", "price": "None", "images": []})
    assert parsed["price"] is None
    assert parsed["image_url"] is None
    assert parsed["title"] == ""


def test_load_interactions_reads_5core_csv_and_keeps_first_event_per_pair(tmp_path):
    path = tmp_path / "ratings.csv"
    lines = ["user_id,parent_asin,rating,timestamp"]
    for user, item, ts in [("u", "i", 2000), ("u", "i", 1000), ("u", "j", 1500)]:
        lines.append(f"{user},{item},5.0,{ts}")
    path.write_text("\n".join(lines) + "\n")
    frame = load_interactions(path)
    assert frame.height == 2
    assert frame["item_id"].to_list() == ["i", "j"]
    assert frame.columns == ["user_id", "item_id", "timestamp", "rating"]


def test_load_items_keeps_only_requested_products(tmp_path):
    path = tmp_path / "meta.jsonl"
    records = []
    for asin in ["A", "B", "C"]:
        records.append(json.dumps({"parent_asin": asin, "title": asin, "categories": ["Toys"]}))
    path.write_text("\n".join(records) + "\n")
    items = load_items(path, {"A", "C"})
    assert items["item_id"].to_list() == ["A", "C"]
    assert items["categories"].to_list() == [["Toys"], ["Toys"]]


def test_raw_files_are_the_5core_ratings_and_the_metadata():
    names = raw_filenames("Video_Games")
    assert names == {
        "ratings": "benchmark/5core/rating_only/Video_Games.csv",
        "meta": "raw/meta_categories/meta_Video_Games.jsonl",
    }
