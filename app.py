
import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="MovieRec AI",
    page_icon="🎬",
    layout="centered"
)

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
    "MovieRec AI | Movie Recommendation System"
)

st.caption(
    "Powered by MovieLens, TF-IDF and Cosine Similarity"
)

st.caption(
    "Educational project using the GroupLens MovieLens dataset."
)
