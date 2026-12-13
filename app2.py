
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CineMatch | Movie Recommendation",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM WEBSITE DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #101018;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #191923;
}

.main-title {
    font-size: 45px;
    font-weight: 800;
    color: #F5C518;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #B8B8C5;
    font-size: 17px;
}

.movie-card {
    background-color: #20202D;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #383849;
    margin-bottom: 12px;
}

.movie-title {
    color: #F5C518;
    font-size: 21px;
    font-weight: bold;
}

.movie-info {
    color: #D0D0D8;
    font-size: 14px;
}

.stButton button {
    background-color: #F5C518;
    color: black;
    border-radius: 10px;
    font-weight: bold;
    border: none;
    width: 100%;
}

.stButton button:hover {
    background-color: #FFD83D;
    color: black;
}

h2, h3 {
    color: #F5C518;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD AND CLEAN DATASET
# =====================================================

@st.cache_data
def load_data():

    movies = pd.read_csv("movies.csv")

    # Clean column names
    movies.columns = movies.columns.str.strip()

    # Check required columns
    required_columns = ["title", "release_status"]

    for col in required_columns:
        if col not in movies.columns:
            raise ValueError(
                f"Required column '{col}' is missing from movies.csv"
            )

    # Remove duplicate rows
    movies = movies.drop_duplicates().copy()

    # Clean text columns
    text_columns = [
        "title",
        "genre",
        "overview",
        "language",
        "industry",
        "release_status"
    ]

    for col in text_columns:
        if col in movies.columns:
            movies[col] = (
                movies[col]
                .fillna("")
                .astype(str)
                .str.strip()
            )
        else:
            movies[col] = ""

    # Convert numerical columns
    for col in ["rating", "release_year"]:
        if col in movies.columns:
            movies[col] = pd.to_numeric(
                movies[col], errors="coerce"
            )

    # Separate released movies
    released_movies = movies[
        movies["release_status"].str.lower() == "released"
    ].copy()

    # Separate upcoming movies
    upcoming_movies = movies[
        movies["release_status"].str.lower() == "upcoming"
    ].copy()

    # Reset index to match TF-IDF matrix
    released_movies = released_movies.reset_index(drop=True)

    upcoming_movies = upcoming_movies.reset_index(drop=True)

    return movies, released_movies, upcoming_movies


# =====================================================
# 4. CREATE TF-IDF MODEL
# =====================================================

@st.cache_resource
def create_model(released_movies):

    # Combine movie information into tags
    released_movies = released_movies.copy()

    released_movies["tags"] = (
        released_movies["genre"] + " " +
        released_movies["overview"] + " " +
        released_movies["language"] + " " +
        released_movies["industry"]
    )

    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(
        stop_words="english"
    )

    tfidf_matrix = tfidf.fit_transform(
        released_movies["tags"]
    )

    return tfidf, tfidf_matrix


# =====================================================
# 5. MOVIE RECOMMENDATION FUNCTION
# =====================================================

def recommend_movies(selected_movie):

    selected_movie = selected_movie.strip().lower()

    # Search for the selected movie
    matching_movies = released_movies[
        released_movies["title"].str.lower()
        == selected_movie
    ]

    if matching_movies.empty:
        return None

    # Find movie index
    movie_index = matching_movies.index[0]

    # Calculate similarity with all movies
    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    # Sort similarity scores in descending order
    similarity_indices = np.argsort(
        similarity_scores
    )[::-1]

    # Remove selected movie itself
    similarity_indices = similarity_indices[
        similarity_indices != movie_index
    ]

    # Select top 5 movies
    top_indices = similarity_indices[:5]

    # Get recommended movies
    recommended_movies = released_movies.iloc[
        top_indices
    ].copy()

    # Add similarity score
    recommended_movies["similarity_score"] = (
        similarity_scores[top_indices] * 100
    )

    return recommended_movies


# =====================================================
# 6. LOAD MODEL
# =====================================================

try:

    movies, released_movies, upcoming_movies = load_data()

    if released_movies.empty:
        st.error("No released movies found in your dataset.")
        st.stop()

    tfidf, tfidf_matrix = create_model(released_movies)

except FileNotFoundError:

    st.error(
        "movies.csv not found! "
        "Please put it in the same folder as app.py."
    )

    st.stop()

except ValueError as error:

    st.error(str(error))
    st.stop()

except Exception as error:

    st.error(f"Unable to load movie data: {error}")
    st.stop()


# =====================================================
# 7. WEBSITE HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🎬 CINEMATCH</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover your next favourite movie with AI-powered recommendations.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# =====================================================
# 8. SIDEBAR
# =====================================================

st.sidebar.title("🎥 CineMatch")

page = st.sidebar.radio(
    "Navigate",
    [
        "Home",
        "Movie Recommendations",
        "Upcoming Movies",
        "Dataset Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.write("### About Project")

st.sidebar.write(
    "CineMatch is a content-based movie recommendation "
    "system developed using Python, Pandas, TF-IDF "
    "and Cosine Similarity."
)


# =====================================================
# 9. HOME PAGE
# =====================================================

if page == "Home":

    st.header("Welcome to CineMatch!")

    st.write(
        "Find movies based on their genre, story, "
        "language and industry."
    )

    # Dataset statistics
    #col1, col2, col3 = st.columns(3)

    #with col1:
        #st.metric(
            #"Total Movies",
            #len(movies)
        #)

    #with col2:
        #st.metric(
            #"Released Movies",
            #len(released_movies)
        #)

    #with col3:
        #st.metric(
            #"Upcoming Movies",
            #len(upcoming_movies)
        #)

    st.divider()

    st.subheader("⭐ Explore Movies")

    st.write(
        "Go to Movie Recommendations from the sidebar "
        "to discover similar movies."
    )


# =====================================================
# 10. MOVIE RECOMMENDATION PAGE
# =====================================================

elif page == "Movie Recommendations":

    st.header("🍿 Find Your Next Movie")

    st.write(
        "Enter the name of a movie you already like."
    )

    movie_names = sorted(
        released_movies["title"].unique().tolist()
    )

    selected_movie = st.selectbox(
        "Choose a movie:",
        movie_names,
        index=None,
        placeholder="Search or select a movie..."
    )

    if st.button("✨ Recommend Movies"):

        if not selected_movie:

            st.warning("Please select a movie first.")

        else:

            recommendations = recommend_movies(
                selected_movie
            )

            if recommendations is None:

                st.error("Movie not found!")

            elif recommendations.empty:

                st.warning(
                    "No other movies available for recommendation."
                )

            else:

                st.success(
                    f"Movies similar to {selected_movie}"
                )

                for _, movie in recommendations.iterrows():

                    with st.container(border=True):

                        col1, col2 = st.columns([3, 1])

                        with col1:

                            st.subheader(
                                "🎬 " + movie["title"]
                            )

                            st.write(
                                "**Genre:**",
                                movie["genre"] or "Not available"
                            )

                            st.write(
                                "**Overview:**",
                                movie["overview"] or "Not available"
                            )

                            st.write(
                                "**Industry:**",
                                movie["industry"] or "Not available"
                            )

                            st.write(
                                "**Language:**",
                                movie["language"] or "Not available"
                            )

                            if "release_year" in movie.index:
                                if pd.notna(movie["release_year"]):
                                    st.write(
                                        "**Release Year:**",
                                        int(movie["release_year"])
                                    )

                        with col2:

                            if pd.notna(movie["rating"]):
                                st.metric(
                                    "⭐ Rating",
                                    round(float(movie["rating"]), 1)
                                )

                            st.metric(
                                "Similarity",
                                f"{movie['similarity_score']:.1f}%"
                            )

                    st.write("")


# =====================================================
# 11. UPCOMING MOVIES PAGE
# =====================================================

elif page == "Upcoming Movies":

    st.header("🚀 Upcoming Movies")

    if upcoming_movies.empty:

        st.info("No upcoming movies available.")

    else:

        st.write(
            f"Total upcoming movies: {len(upcoming_movies)}"
        )

        display_columns = [
            col for col in [
                "title",
                "genre",
                "industry",
                "release_date",
                "release_year"
            ]
            if col in upcoming_movies.columns
        ]

        st.dataframe(
            upcoming_movies[display_columns],
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# 12. DATASET ANALYSIS PAGE
# =====================================================

elif page == "Dataset Analysis":

    st.header("📊 Movie Dataset Analysis")

    st.subheader("Movies by Industry")

    industry_counts = movies["industry"].replace(
        "", "Unknown"
    ).value_counts()

    st.bar_chart(industry_counts)

    st.divider()

    st.subheader("Movies by Genre")

    genre_counts = movies["genre"].replace(
        "", "Unknown"
    ).value_counts().head(10)

    st.bar_chart(genre_counts)

    st.divider()

    st.subheader("Movie Ratings")

    if movies["rating"].notna().any():

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Average Rating",
                round(movies["rating"].mean(), 2)
            )

        with col2:
            st.metric(
                "Highest Rating",
                movies["rating"].max()
            )

        with col3:
            st.metric(
                "Lowest Rating",
                movies["rating"].min()
            )

    else:

        st.info("No numerical rating data available.")

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        movies.head(20),
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#A0A0AA;">
        🎬 CineMatch | Movie Recommendation System<br>
        Developed using Python, Pandas, Scikit-learn and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
