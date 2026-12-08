import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="MovieRec AI",
    page_icon="🎬",
    layout="centered"
)

st.markdown("""
<style>

.stApp {
    background-color: #131E29;
    background-image: 
        radial-gradient(circle at 50% 0%, rgba(45, 165, 210, 0.32) 0%, rgba(19, 30, 41, 0) 65%),
        radial-gradient(circle at 85% 90%, rgba(45, 165, 210, 0.14) 0%, rgba(19, 30, 41, 0) 45%);
}

    .stApp h1 {
        font-size: 54px !important;
        font-weight: 800 !important;
        white-space: nowrap;
    }

    @media (max-width: 600px) {
        .stApp h1 {
            font-size: clamp(28px, 8vw, 54px) !important;
        }
    }

    .stApp [data-testid="stButton"] button:is(
        [kind="primary"], [data-testid="stBaseButton-primary"]
    ) {
        background-color: #249154 !important;
        border-color: #249154 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        box-shadow: none !important;
    }

    .stApp [data-testid="stButton"] button:is(
        [kind="primary"], [data-testid="stBaseButton-primary"]
    ) p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    .stApp [data-testid="stButton"] button:is(
        [kind="primary"], [data-testid="stBaseButton-primary"]
    ):is(:hover, :focus, :focus-visible, :active) {
        background-color: #1d7645 !important;
        border-color: #1d7645 !important;
        color: #FFFFFF !important;
        box-shadow: none !important;
        outline: none !important;
    }

    .stApp [data-testid="stButton"] button:is(
        [kind="primary"], [data-testid="stBaseButton-primary"]
    ):focus-visible {
        outline: 2px solid #249154 !important;
        outline-offset: 3px !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_data():
    movies = pd.read_csv('movies_cleaned.csv')

    tfidf = TfidfVectorizer(
        tokenizer=lambda x: x.split('|'),
        token_pattern=None
    )

    matrix = tfidf.fit_transform(movies['genres'])

    return movies, matrix

movies, tfidf_matrix = load_data()


def recommend_movies(idx):

    similarity = cosine_similarity(
        tfidf_matrix[idx], tfidf_matrix
    ).flatten()

    results = movies.copy()

    results['similarity'] = similarity

    results['score'] = (
        0.8 * similarity +
        0.2 * (results['weighted_rating'] / 5)
    )

    results = results.drop(index=idx)

    results = results[results['similarity'] > 0]

    return results.sort_values(
        'score', ascending=False
    ).head(5)


st.title("🎬 MovieRec AI")

st.subheader("Find your next favorite movie")

st.write(
    "Select a movie you like and discover "
    "five similar movies based on genres and ratings."
)

st.divider()

selected_movie = st.selectbox(
    "Select a movie",
    options=movies.sort_values('title').index,
    format_func=lambda i: movies.loc[i, 'title']
)

if st.button("Get Recommendations", type="primary",
             use_container_width=True):

    recommendations = recommend_movies(selected_movie)

    st.subheader("Recommended Movies")

    for rank, (_, movie) in enumerate(
        recommendations.iterrows(), start=1
    ):

        with st.container(border=True):

            st.markdown(f"### {rank}. {movie['title']}")

            st.write(
                "Genres: " +
                movie['genres'].replace('|', ', ')
            )

            if pd.notna(movie['average_rating']):
                st.write(
                    f"⭐ Rating: "
                    f"{movie['average_rating']:.2f}/5"
                )
            else:
                st.write("Rating: Not available")

            st.write(
                f"Similarity: {movie['similarity']:.1%}"
            )

            st.progress(float(movie['similarity']))

st.divider()

st.caption(
    "MovieRec AI | Movie Recommendation System | Prompt Pirates Project for AI"
)

st.caption(
    "The Grouplens MovieLens Dataset."
)



