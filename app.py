
from pathlib import Path

import pandas as pd
import streamlit as st

from retrieval.combined_search import search_books
from retrieval.weighted_search import weighted_search
from evaluation.evaluate import evaluate


# Page configuration
st.set_page_config(
    page_title="Library Catalogue Search",
    page_icon="📚",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

books = pd.read_csv(ROOT / "dataset" / "books.csv")
queries = pd.read_csv(ROOT / "evaluation" / "queries.csv")


# Custom interface styling
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.3);
        padding: 18px;
        border-radius: 12px;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# Sidebar
with st.sidebar:
    st.title("📚 Library Search")
    st.caption("Information Retrieval Project")

    page = st.radio(
        "Navigation",
        ["Search Catalogue", "Evaluation Dashboard", "Methodology"]
    )

    st.divider()

    st.subheader("Retrieval Methods")
    st.markdown("""
    **Method 1:** Combined-Text Search

    **Method 2:** Weighted Field-Based Search
    """)

    st.divider()

    st.subheader("Field Weights")
    st.write("Title — 50%")
    st.progress(0.5)

    st.write("Author — 20%")
    st.progress(0.2)

    st.write("Subject — 30%")
    st.progress(0.3)

    st.divider()
    st.caption("Academic Information Retrieval Project")


# Main header
st.title("📚 Library Catalogue Search")

st.caption(
    "Comparative Analysis of Combined-Text "
    "and Weighted Field-Based Retrieval"
)

c1, c2, c3 = st.columns(3)

c1.metric("Books in Catalogue", len(books))
c2.metric("Retrieval Methods", 2)
c3.metric("Evaluation Queries", len(queries))

st.divider()


# Display ranked search results
def display_results(results):

    if not results:
        st.warning("No matching books found.")
        return

    st.success(f"{len(results)} matching books retrieved")

    for rank, book in enumerate(results, start=1):

        with st.container(border=True):

            st.markdown(f"**{rank}. {book['title']}**")

            st.caption(
                f"Book ID: {book['book_id']} | "
                f"Year: {book['year']}"
            )

            st.write(f"**Author:** {book['author']}")
            st.write(f"**Subject:** {book['subject']}")

            score = float(book["score"])

            st.write(f"**Relevance Score:** {score:.4f}")

            st.progress(
                max(0.0, min(1.0, score))
            )


# SEARCH PAGE
if page == "Search Catalogue":

    st.header("Search the Library Catalogue")

    query = st.text_input(
        "Enter your search query",
        placeholder="Search by title, author, subject or year..."
    )

    col1, col2 = st.columns([3, 1])

    with col1:
        method = st.selectbox(
            "Retrieval Method",
            [
                "Compare Both Methods",
                "Combined-Text Search",
                "Weighted Field-Based Search"
            ]
        )

    with col2:
        top_k = st.selectbox(
            "Number of Results",
            [3, 5, 10],
            index=1
        )

    search_clicked = st.button(
        "🔍 Search Catalogue",
        type="primary",
        use_container_width=True
    )

    if search_clicked:

        if not query.strip():
            st.warning("Please enter a search query.")

        else:
            st.divider()
            st.subheader(f'Search Results for "{query}"')

            if method == "Compare Both Methods":

                combined = search_books(query, top_k)
                weighted = weighted_search(query, top_k)

                left, right = st.columns(2)

                with left:
                    st.subheader("Method 1: Combined-Text")
                    st.caption("TF-IDF + Cosine Similarity")
                    display_results(combined)

                with right:
                    st.subheader("Method 2: Weighted Search")
                    st.caption("Field-Based TF-IDF")
                    display_results(weighted)

            elif method == "Combined-Text Search":

                st.subheader("Combined-Text Search Results")
                display_results(search_books(query, top_k))

            else:

                st.subheader("Weighted Search Results")
                display_results(weighted_search(query, top_k))

    else:

        st.info(
            "Enter a query and click Search Catalogue "
            "to retrieve ranked book results."
        )

        st.subheader("Suggested Queries")

        st.write(
            "Computer Networks · William Stallings · "
            "Cryptography · Operating Systems · "
            "Artificial Intelligence · Machine Learning"
        )


# EVALUATION PAGE
elif page == "Evaluation Dashboard":

    st.header("Retrieval Performance Evaluation")

    st.write(
        "Compare both retrieval methods using the shared "
        "queries and relevance judgements."
    )

    if st.button("Run Evaluation", type="primary"):

        with st.spinner("Evaluating retrieval methods..."):
            table = evaluate()

        if not table.empty:

            combined_p = table["combined_precision@5"].mean()
            weighted_p = table["weighted_precision@5"].mean()

            combined_map = table["combined_AP@5"].mean()
            weighted_map = table["weighted_AP@5"].mean()

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Combined P@5",
                f"{combined_p:.3f}"
            )

            c2.metric(
                "Weighted P@5",
                f"{weighted_p:.3f}"
            )

            c3.metric(
                "Combined MAP@5",
                f"{combined_map:.3f}"
            )

            c4.metric(
                "Weighted MAP@5",
                f"{weighted_map:.3f}"
            )

            st.subheader("Overall Performance")

            comparison = pd.DataFrame({
                "Metric": ["Precision@5", "MAP@5"],
                "Combined Search": [combined_p, combined_map],
                "Weighted Search": [weighted_p, weighted_map]
            }).set_index("Metric")

            st.bar_chart(comparison, stack=False)

            st.subheader("Per-Query Evaluation")

            st.dataframe(
                table.round(4),
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Precision@5 Comparison")

            st.bar_chart(
    table.set_index("query")[
        ["combined_precision@5",
         "weighted_precision@5"]
    ],
    stack=False
)


# METHODOLOGY PAGE
else:

    st.header("Retrieval Methodology")

    st.subheader("Method 1 — Combined-Text Search")

    st.write("""
    Title, author, subject and publication year are combined
    into a single searchable document for each book.

    TF-IDF converts the documents and query into numerical
    vectors. Cosine similarity measures their similarity,
    and books are ranked in descending order.
    """)

    st.latex(
        r"\cos(q,d)=\frac{q\cdot d}{\|q\|\|d\|}"
    )

    st.divider()

    st.subheader("Method 2 — Weighted Field-Based Search")

    st.write("""
    Title, author and subject are vectorized independently.
    Their cosine similarity scores are combined using
    predefined field weights. Publication year is displayed
    but is not used in weighted scoring.
    """)

    st.latex(
        r"S=0.5S_{title}+0.2S_{author}+0.3S_{subject}"
    )

    st.table(pd.DataFrame({
        "Field": ["Title", "Author", "Subject"],
        "Weight": ["50%", "20%", "30%"]
    }))

    st.divider()

    st.subheader("Evaluation Metrics")

    st.markdown("""
    - **Precision@5:** Proportion of the five retrieval
      positions occupied by relevant books.
    - **AP@5:** Average precision considering the ranking
      positions of relevant books.
    - **MAP@5:** Mean AP@5 across all evaluation queries.
    """)

st.divider()
st.caption(
    "Library Catalogue Search | Information Retrieval Project"
)
