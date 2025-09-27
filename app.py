import os
import json
import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# -------------------------------

# -------------------------------
BIBLE_PATH = "Bible-kjv"

st.set_page_config(page_title="📖 Bible Search (KJV)", page_icon="🙏", layout="wide")

# -------------------------------
# 📘 Load Bible Data
# -------------------------------
@st.cache_data
def load_bible(path):
    bible = {}
    for filename in os.listdir(path):
        if filename.endswith(".json"):
            with open(os.path.join(path, filename), "r", encoding="utf-8") as f:
                data = json.load(f)
                book_name = data.get("book", filename.replace(".json", ""))
                bible[book_name] = data
    return bible

bible = load_bible(BIBLE_PATH)
st.sidebar.success(f"✅ Loaded {len(bible)} books")


# -------------------------------
# 🔎 Keyword Search
# -------------------------------
def keyword_search(query, bible, max_results=10):
    results = []
    for book_name, book_data in bible.items():
        chapters = book_data.get("chapters", [])
        for chapter in chapters:
            chapter_num = chapter["chapter"]
            for verse_obj in chapter["verses"]:
                verse_num = verse_obj["verse"]
                text = verse_obj["text"]
                if query.lower() in text.lower():
                    results.append((f"{book_name} {chapter_num}:{verse_num}", text))
                    if len(results) >= max_results:
                        return results
    return results


# -------------------------------
# 🧠 Semantic Search
# -------------------------------
@st.cache_resource
def build_semantic_index(bible):
    verses = []
    refs = []

    for book_name, book_data in bible.items():
        chapters = book_data.get("chapters", [])
        for chapter in chapters:
            chapter_num = chapter["chapter"]
            for verse_obj in chapter["verses"]:
                verse_num = verse_obj["verse"]
                text = verse_obj["text"]
                verses.append(text)
                refs.append(f"{book_name} {chapter_num}:{verse_num}")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(verses, convert_to_numpy=True, show_progress_bar=False)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return model, index, verses, refs

model, index, verses, refs = build_semantic_index(bible)


def semantic_search(query, top_k=5):
    q_vec = model.encode([query], convert_to_numpy=True)
    D, I = index.search(q_vec, top_k)
    return [(refs[i], verses[i]) for i in I[0]]


# -------------------------------
# 🌐 Streamlit UI
# -------------------------------
st.title("📖 Bible Search (KJV)")
st.markdown("Search the Bible by **keyword** or **meaning** (semantic search).")

search_type = st.radio("🔎 Search type", ["Keyword", "Semantic"], horizontal=True)
query = st.text_input("Enter your search query", placeholder="e.g., love, forgiveness, God is merciful")
top_k = st.slider("Number of results", 1, 20, 5)

if st.button("Search"):
    if not query.strip():
        st.warning("⚠️ Please enter a search term.")
    else:
        st.subheader("🔎 Results:")
        if search_type == "Keyword":
            results = keyword_search(query, bible, max_results=top_k)
        else:
            results = semantic_search(query, top_k=top_k)

        if results:
            for ref, verse in results:
                st.markdown(f"**{ref}** — {verse}")
        else:
            st.info("❌ No results found. Try another word or phrase.")

# -------------------------------
# 📊 Sidebar Info
# -------------------------------
st.sidebar.title("ℹ️ About")
st.sidebar.markdown("""
This app lets you explore the **King James Bible**  
by searching with:
- 🔤 **Keyword** — exact word match  
- 🧠 **Semantic** — meaning-based match  

Built with ❤️ using **Streamlit** + **Sentence Transformers**.
""")


