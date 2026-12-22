"""Streamlit shop front: fill a basket (shopping mode) or browse an existing customer's blocks."""

import os
from typing import Any

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
TIMEOUT = float(os.environ.get("API_TIMEOUT", "30"))
COLUMNS = 5
SEARCH_RESULTS = COLUMNS * 2
MODES = ("Go shopping", "Existing customer")
BLOCKS = [
    ("final", "Top picks for you", "LightGBM reranker over every source"),
    ("for-you", "Recommended for you", "SASRec on your purchase sequence"),
    ("bought-together", "Frequently bought together", "Co-purchases of your recent items"),
    ("similar", "Similar products", "Text + image (CLIP) similarity, new products promoted"),
]
BASKET_BLOCKS = [
    ("for-you", "Recommended next", "SASRec on the order in which you filled the basket"),
    ("bought-together", "Frequently bought together", "Co-purchases of the basket items"),
    ("final", "Top picks for your basket", "LightGBM reranker over every source"),
]
BASKET_ANCHOR = "basket"


@st.cache_data(ttl=300)
def get(path: str, params: tuple[tuple[str, Any], ...] = ()) -> Any:
    """GET a JSON resource from the API (cached for five minutes)."""
    response = requests.get(f"{API_URL}{path}", params=dict(params), timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def post(path: str, body: dict[str, Any]) -> Any:
    """POST a JSON body to the API (never cached: the basket changes at every click)."""
    response = requests.post(f"{API_URL}{path}", json=body, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def price_label(price: float | None) -> str:
    """Formatted price, or a dash when unknown."""
    return "–" if price is None else f"${price:,.2f}"


def short(title: str, length: int) -> str:
    """Title cut to `length` characters."""
    return f"{title[:length]}{'…' if len(title) > length else ''}"


def product_card(item: dict[str, Any], caption: str = "") -> None:
    """Image, title, price and badges of one product."""
    if item.get("image_url"):
        st.image(item["image_url"], width="stretch")
    st.markdown(f"**{short(item['title'], 70)}**")
    badges = price_label(item.get("price"))
    if item.get("is_new"):
        badges += "  ·  🆕 new"
    st.caption(f"{badges}{'  ·  ' + caption if caption else ''}")


def basket_state(category: str) -> list[dict[str, Any]]:
    """The basket of this browser session, emptied when the shop (category) changes."""
    if st.session_state.get("basket_category") != category:
        st.session_state["basket"] = []
        st.session_state["basket_category"] = category
        st.session_state["similar_of"] = None
    return st.session_state["basket"]


def add_to_basket(item: dict[str, Any]) -> None:
    """Append a product to the basket (once)."""
    basket = st.session_state["basket"]
    for row in basket:
        if row["item_id"] == item["item_id"]:
            return
    basket.append({"item_id": item["item_id"], "title": item["title"], "price": item["price"]})


def remove_from_basket(item_id: str) -> None:
    """Remove one product from the basket."""
    kept: list[dict[str, Any]] = []
    for row in st.session_state["basket"]:
        if row["item_id"] != item_id:
            kept.append(row)
    st.session_state["basket"] = kept


def empty_basket() -> None:
    """Remove every product from the basket."""
    st.session_state["basket"] = []


def show_similar(item: dict[str, Any], anchor: str) -> None:
    """Open the alternatives of a product below the row (`anchor`) where it was clicked."""
    st.session_state["similar_of"] = {
        "item_id": item["item_id"],
        "title": item["title"],
        "anchor": anchor,
    }


def close_similar() -> None:
    """Close the alternatives section."""
    st.session_state["similar_of"] = None


def basket_ids(basket: list[dict[str, Any]]) -> list[str]:
    """Item ids of the basket, in the order they were added."""
    ids: list[str] = []
    for row in basket:
        ids.append(row["item_id"])
    return ids


def add_button(item: dict[str, Any], section: str, in_basket: set[str], full: bool) -> None:
    """Add-to-basket button of a product card (disabled when present or when full)."""
    if item["item_id"] in in_basket:
        st.button("In basket ✓", key=f"add-{section}-{item['item_id']}", disabled=True)
        return
    st.button(
        "Add to basket",
        key=f"add-{section}-{item['item_id']}",
        on_click=add_to_basket,
        args=(item,),
        disabled=full,
    )


def product_row(
    items: list[dict[str, Any]],
    captions: list[str] | None = None,
    section: str | None = None,
    in_basket: set[str] | None = None,
    full: bool = False,
    anchor: str | None = None,
) -> None:
    """Products in rows of COLUMNS cards; with a `section`, "Add to basket" and "See similar"."""
    for start in range(0, len(items), COLUMNS):
        columns = st.columns(COLUMNS)
        for offset, item in enumerate(items[start : start + COLUMNS]):
            with columns[offset]:
                caption = captions[start + offset] if captions else ""
                product_card(item, caption)
                if section is not None:
                    add_button(item, section, in_basket or set(), full)
                    st.button(
                        "See similar",
                        key=f"similar-{section}-{item['item_id']}",
                        on_click=show_similar,
                        args=(item, anchor or section),
                    )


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


def basket_sidebar(basket: list[dict[str, Any]], limit: int) -> None:
    """The basket, always visible in the sidebar: one remove button per product, and "Empty"."""
    st.sidebar.header(f"🛒 Basket ({len(basket)})")
    if not basket:
        st.sidebar.caption("Empty: search products and add them to see recommendations.")
        return
    total = 0.0
    for row in basket:
        left, middle, right = st.sidebar.columns([4, 1, 1])
        left.markdown(f"{short(row['title'], 45)}  \n{price_label(row['price'])}")
        middle.button(
            "≈",
            key=f"similar-{BASKET_ANCHOR}-{row['item_id']}",
            on_click=show_similar,
            args=(row, BASKET_ANCHOR),
            help="See similar products",
        )
        right.button(
            "✕",
            key=f"remove-{row['item_id']}",
            on_click=remove_from_basket,
            args=(row["item_id"],),
            help="Remove from the basket",
        )
        if row["price"] is not None:
            total += row["price"]
    st.sidebar.caption(f"Total (products with a price): {price_label(total)}")
    if len(basket) >= limit:
        st.sidebar.warning(f"The basket is full ({limit} products).")
    st.sidebar.button("Empty basket", key="empty-basket", on_click=empty_basket)


def alternatives(anchor: str, name: str, k: int, in_basket: set[str], full: bool) -> None:
    """Alternatives of the product whose "See similar" was clicked in the row `anchor`."""
    chosen = st.session_state.get("similar_of")
    if not chosen or chosen["anchor"] != anchor:
        return
    found = get(f"/items/{chosen['item_id']}/similar", (("k", k), ("category", name)))["items"]
    with st.container(border=True):
        st.subheader(f"Alternatives to “{short(chosen['title'], 60)}”")
        st.caption("Closest products in the text + image (CLIP) space, any category")
        st.button("Close", key="close-similar", on_click=close_similar)
        product_row(found, section="alternatives", in_basket=in_basket, full=full, anchor=anchor)


def shopping_page(shop: dict[str, Any], k: int) -> None:
    """Search, fill the basket and see the basket blocks in the order of the purchase moment."""
    name = shop["name"]
    basket = basket_state(name)
    limit = shop["max_basket_items"]
    basket_sidebar(basket, limit)
    in_basket = set(basket_ids(basket))
    full = len(basket) >= limit
    alternatives(BASKET_ANCHOR, name, k, in_basket, full)
    query = st.text_input("Search products", key=f"query-{name}", placeholder="e.g. lego, mario")
    params = (("q", query), ("limit", SEARCH_RESULTS), ("category", name))
    found = get("/items/search", params)["items"]
    st.subheader(f"Results for “{query.strip()}”" if query.strip() else "Popular right now")
    if not found:
        st.info("No product title contains every word of the search.")
    product_row(found, section="search", in_basket=in_basket, full=full)
    alternatives("search", name, k, in_basket, full)
    try:
        body = post(
            "/recommendations/session", {"category": name, "items": basket_ids(basket), "k": k}
        )
    except requests.HTTPError as error:
        st.error(f"The API refused the basket: {error.response.text}")
        return
    for block, title, explanation in BASKET_BLOCKS:
        st.divider()
        st.subheader(title)
        if basket:
            note = f"{explanation}, without near duplicates of the basket items"
        else:
            note = "Popular products until the basket has an item"
        st.caption(f"{note} · basket blocks served in {body['latency_ms']:.0f} ms")
        product_row(body["blocks"][block], section=block, in_basket=in_basket, full=full)
        alternatives(block, name, k, in_basket, full)


def customer_page(shop: dict[str, Any], k: int) -> None:
    """History and the four blocks of an existing customer of the shop."""
    name = shop["name"]
    user_id = customer_picker(name)
    if user_id is None:
        return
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


def main() -> None:
    """Render the shop page in the chosen mode."""
    st.set_page_config(page_title="shop-rec", page_icon="🛍️", layout="wide")
    try:
        shop = category_picker()
    except requests.RequestException as error:
        st.title("🛍️ shop-rec")
        st.error(f"API unreachable at {API_URL}: {error}")
        return
    st.title(f"🛍️ shop-rec · {shop['label']} store")
    st.caption(
        f"Amazon Reviews 2023, {shop['label']} (5-core): {shop['items']:,} products, "
        f"{shop['users']:,} customers. The shop's 'today' is the split cutoff, {shop['cutoff']}."
    )
    mode = st.sidebar.radio("Mode", MODES)
    k = st.sidebar.slider("Products per block", 5, 20, 10, step=5)
    try:
        if mode == MODES[0]:
            shopping_page(shop, k)
        else:
            customer_page(shop, k)
    except requests.RequestException as error:
        st.error(f"API unreachable at {API_URL}: {error}")


if __name__ == "__main__":
    main()
