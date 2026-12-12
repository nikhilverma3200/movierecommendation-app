import pandas as pd 

movies = pd.read_csv('movies.csv')        # Loads the movie data from a CSV file into a pandas DataFrame.
movies = movies.fillna(" ")              # Will make the system to easily neglect the blank columns as string. 

released_movies = movies[
    movies["release_status"].str.lower() == "released"
].copy()

upcoming_movies = movies[
    movies["release_status"].str.lower() == "upcoming"
].copy()

print(movies.head())                      # Prints the first few(5) rows of the DataFrame to give an overview of the data.

print("\nDataset shape:")                 # Display dataset information 
print(movies.shape)

print("\nColumn Names:")                  # Display column names
print(movies.columns.tolist())

print("\nMissing Values:")                # Display the count of missing values in each column 
print(movies.isnull().sum())


print("\nDuplicated Movies:")             # Display the count of duplicated rows in the DataFrame
print(movies.duplicated().sum())

movies = movies.drop_duplicates()         # Removes any duplicated rows from the DataFrame to ensure data integrity.

print("\nMovies.shape")                   # Display the shape of the DataFrame after removing duplicates
print(movies.shape)


movies.columns = movies.columns.str.strip()                # Strips any leading or trailing whitespace from the column names to avoid potential issues with column access.

print("\nColumns name after stripping whitespaces:")          # Display the column names after stripping whitespace
print(movies.columns.tolist())

# Check for missing values in text columns

print("\nMissing Values after dropping duplicates:")                # Display the count of missing values in each column after removing duplicates
print(movies.isnull().sum())

text_columns = ['genre', 'overview','language','industry']                # Defines a list of columns that are expected to contain text data. 

for column in text_columns:
    if column in movies.columns:
       movies[column] = movies[column].fillna("")                    # Fills any missing values in the specified text columns with an empty string to ensure that there are no NaN values in these columns.

print ("\nMissing Values after filling missing values in text columns:")                # Display the count of missing values in each column after filling missing values in text columns.
print(movies.isnull().sum())


# ------------------Starting of the EDA (Exploratory Data Analysis) process------------------ 


print("Display how many movies belong to which industry ")                      # Checks the distribution of movies across different industries (e.g., Bollywood, Hollywood) by counting the occurrences of each unique value in the 'industry' column.
print(movies['industry'].value_counts())

print("\nDisplay the mean, maximum, and minimum values of rating of movies  ")                   # Calculates and displays the average rating of all movies in the dataset by computing the mean of the 'rating' column.
print(movies['rating'].mean())
print(movies['rating'].max())                                            # Displays the highest rating value among all movies in the dataset by finding the maximum value in the 'rating' column.
print(movies['rating'].min())    

print(movies['release_year'].min())                              # Displays the earliest release year among all movies in the dataset by finding the minimum value in the 'release_year' column.
print(movies['release_year'].max())                            # Displays the latest release year among all movies in the dataset by finding the maximum value in the 'release_year' column.

print("\nthe how frequently each genre appears in the dataset")                   # Checks the distribution of movies across different genres by counting the occurrences of each unique value in the 'genre' column.
print(movies['genre'].value_counts())                                            # Displays the count of movies for each unique genre.

print(movies.shape) 
print(movies.head())
print(movies.tail())


#-------Understanding data types of each column in the dataset-----------------


movies.info()                        # Displays a concise summary of the DataFrame, including the data types of each column, the number of non-null entries, and memory usage.


combined = released_movies['genre'] + " " + released_movies['overview']          # Combines the 'genre' and 'overview' columns into a single string for each movie, which can be useful for text-based analysis or recommendations.
print(combined.head())

#------Assigning the combined column to a new column in the DataFrame for further analysis or processing.-----------------

released_movies['tags']= combined

print(released_movies[['genre', 'title', 'overview', 'tags']].head())


#-----------------Starting of TF-IDF Vectorization-----------------

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer()                          # Creates an instance of the TfidfVectorizer class, which will be used to convert the text data in the 'tags' column into a matrix of TF-IDF features. This is a common technique in natural language processing to quantify the importance of words in documents.
tfidf_martix = tfidf.fit_transform(released_movies['tags'])               # Fits the TF-IDF vectorizer to the 'tags' column of the DataFrame and transforms the text data into a sparse matrix of TF-IDF features. Each row corresponds to a movie, and each column corresponds to a unique word in the combined text data.

print(tfidf_martix.shape)


#-----------------Starting of Cosine Similarity-----------------

from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(tfidf_martix)                    # Computes the cosine similarity between all pairs of movies based on their TF-IDF feature vectors. The result is a square matrix where each entry (i, j) represents the similarity between movie i and movie j.
# print(similarity)

#   similarity_indices =similarity[0].argsort()[::-1]              # Sorts the indices of the movies based on their similarity to the first movie (movie at index 0) in descending order. The argsort() function returns the indices that would sort the array, and [::-1] reverses the order to get descending similarity.
#   print(similarity_indices)                                           # Prints the indices of the movies sorted by their similarity to the first movie (movie at index 0). The argsort() function returns the indices that would sort the array, and [::-1] reverses the order to get descending similarity.
#   similarity_indices = similarity_indices[similarity_indices != 0]           # Removes the index of the movie itself (which would have a similarity of 1) from the list of similarity indices, leaving only the indices of other movies sorted by their similarity to the first movie.     


# -----------Printing top 5 movies or index after removing the selected one-----------------------

# top_indices = similarity_indices[:5]
# print(top_indices)

# recommended_movies = movies.iloc[top_indices]['title']                # iloc used to convert the index into the title name again 
# print(recommended_movies)


# -------------------Now for the each selescted movies by user-------------

#condition = movies['title'] == selected_movie
#matching_movie = movies[condition]
#movie_index = matching_movie.index[0]

def recommend_movies(selected_movie):

    # Check whether movie exists

    # Find the movie index

    # Calculate and sort similarity scores

    # Select top 5 movies

    # Return recommendations 

    # selected_movie = input("Enter the movie name: ")                       # It will ask for input for movie name 
 if selected_movie in movies['title'].str.strip().str.lower().values:                           # if-else condition                   
  print("Movie Found! ")  
  movie_index = movies[movies['title'].str.strip().str.lower() == selected_movie].index[0]      #                

  similarity_indices = similarity[movie_index].argsort()[::-1]
  similarity_indices = similarity_indices[similarity_indices != movie_index]

  top_indices = similarity_indices[:5]
  print(top_indices)

  recommended_movies = movies.iloc[top_indices]['title']                # iloc used to convert the index into the title name again 
  return(recommended_movies).tolist()
                                               #  if true than move to similarity other wise not found 
 else:
   return("Movie not found! ")
    
   


# movie_index = movies[movies['title'] == selected_movie].index[0]                   

# similarity_indices = similarity[movie_index].argsort()[::-1]
# similarity_indices = similarity_indices[similarity_indices != movie_index]

#-----------Printing top 5 movies or index after selected_movies by user-------------

# top_indices = similarity_indices[:5]
# print(top_indices)

# recommended_movies = movies.iloc[top_indices]['title']                # iloc used to convert the index into the title name again 
# print(recommended_movies)

#if selected_movie in movies['title'].values:
#  print("Movie Found: ")
#else:
#  print("Movie not found! ")

selected_movie = input("Enter movie name: ").strip().lower()            # Ask for input of movies name 
print(recommend_movies(selected_movie))                    # Will follow the whole recommendation function by it self  



print("\nUpcoming Movies:")
print(upcoming_movies[["title", "release_status", "release_date"]])
#___________________main page_______________________________________________
import streamlit as st
#      1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Cine | Movie Recommendation",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)
# =====================================================
# 2. CUSTOM WEBSITE DESIGN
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
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Movies",
            len(movies)
        )

    with col2:
        st.metric(
            "Released Movies",
            len(released_movies)
        )

    with col3:
        st.metric(
            "Upcoming Movies",
            len(upcoming_movies)
        )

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

