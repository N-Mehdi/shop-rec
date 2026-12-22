"""Streamlit shop front: pick a shop (category) and a customer, see the recommendation blocks."""

import os
from typing import Any

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
TIMEOUT = float(os.environ.get("API_TIMEOUT", "30"))
COLUMNS = 5
BLOCKS = [
    ("final", "Top picks for you", "LightGBM reranker over every source"),
    ("for-you", "Recommended for you", "SASRec on your purchase sequence"),
    ("bought-together", "Frequently bought together", "Co-purchases of your recent items"),
    ("similar", "Similar products", "Text + image (CLIP) similarity, new products promoted"),
]


@st.cache_data(ttl=300)
def get(path: str, params: tuple[tuple[str, Any], ...] = ()) -> Any:
    """GET a JSON resource from the API (cached for five minutes)."""
    response = requests.get(f"{API_URL}{path}", params=dict(params), timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def price_label(price: float | None) -> str:
    """Formatted price, or a dash when unknown."""
    return "–" if price is None else f"${price:,.2f}"


def product_card(item: dict[str, Any], caption: str = "") -> None:
    """Image, title, price and badges of one product."""
    if item.get("image_url"):
        st.image(item["image_url"], width="stretch")
    title = item["title"]
    st.markdown(f"**{title[:70]}{'…' if len(title) > 70 else ''}**")
    badges = price_label(item.get("price"))
    if item.get("is_new"):
        badges += "  ·  🆕 new"
    st.caption(f"{badges}{'  ·  ' + caption if caption else ''}")


def product_row(items: list[dict[str, Any]], captions: list[str] | None = None) -> None:
    """Products laid out in rows of COLUMNS cards."""
    for start in range(0, len(items), COLUMNS):
        columns = st.columns(COLUMNS)
        for offset, item in enumerate(items[start : start + COLUMNS]):
            with columns[offset]:
                caption = captions[start + offset] if captions else ""
                product_card(item, caption)


def category_picker() -> dict[str, Any]:
    """Sidebar selector of the shops served by the API (the default category first)."""
    st.sidebar.header("Shop")
    categories = get("/categories")
    labels: list[str] = []
    for category in categories:
        labels.append(category["label"])
    choice = st.sidebar.selectbox(
        "Category", range(len(categories)), format_func=labels.__getitem__
    )
    return categories[choice]


def customer_picker(category: str) -> str | None:
    """Sidebar selector of demo customers of a shop."""
    st.sidebar.header("Customer")
    min_history = st.sidebar.slider("Minimum purchases", 2, 10, 3)
    query = (("limit", 200), ("min_history", min_history), ("category", category))
    users = get("/users", query)
    if not users:
        st.sidebar.warning("No customer with that many purchases.")
        return None
    labels: list[str] = []
    for user in users:
        labels.append(f"{user['user_id'][:12]}… ({user['purchases']} purchases)")
    choice = st.sidebar.selectbox(
        "Pick a customer", range(len(users)), format_func=labels.__getitem__
    )
    return users[choice]["user_id"]


def main() -> None:
    """Render the shop page."""
    st.set_page_config(page_title="shop-rec", page_icon="🛍️", layout="wide")
    try:
        shop = category_picker()
        name = shop["name"]
        st.title(f"🛍️ shop-rec · {shop['label']} store")
        st.caption(
            f"Amazon Reviews 2023, {shop['label']} (5-core): {shop['items']:,} products, "
            f"{shop['users']:,} customers. The shop's 'today' is the split cutoff, "
            f"{shop['cutoff']}."
        )
        user_id = customer_picker(name)
    except requests.RequestException as error:
        st.title("🛍️ shop-rec")
        st.error(f"API unreachable at {API_URL}: {error}")
        return
    if user_id is None:
        return
    k = st.sidebar.slider("Products per block", 5, 20, 10, step=5)
    history = get(f"/users/{user_id}/history", (("category", name),))["items"]
    st.subheader(f"Purchase history ({len(history)})")
    recent = list(reversed(history))[: COLUMNS * 2]
    dates: list[str] = []
    for item in recent:
        dates.append(item["date"])
    product_row(recent, dates)
    for block, title, explanation in BLOCKS:
        st.divider()
        body = get(f"/recommendations/{user_id}/{block}", (("k", k), ("category", name)))
        st.subheader(title)
        st.caption(f"{explanation} · served in {body['latency_ms']:.0f} ms")
        product_row(body["items"])


if __name__ == "__main__":
    main()
