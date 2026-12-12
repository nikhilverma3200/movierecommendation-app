# Movie-Recommendation-System

**Author:** Nikhil Verma  
**Created by:**Nikhil Verma  (with  Neev Ahirwar& Piyush Dahat)  
**Core Objective:** Reduce decision fatigue and search time by providing relevant movie recommendations based on movie genres and descriptions.

# Description

## Overview

With thousands of movies available on streaming platforms, users often face choice overload—spending excessive time scrolling and feeling less satisfied with their selection.

This **Movie Recommendation System** aims to solve this problem by analysing movie features such as genres and plot descriptions to suggest similar movies, helping users discover relevant films more easily.

## Features & Architecture

* **Recommendation Technique:** Content-Based Filtering.
* **Text Processing:** TF-IDF (Term Frequency–Inverse Document Frequency).
* **Similarity Calculation:** Cosine Similarity.
* **Dataset:** Movie information stored in a CSV file.
* **Interface:** Streamlit-based web application(planned for the next development stage).

## Data Entities

The proposed system design includes:

* **User:** Stores user details (`User_ID`, `Name`).
* **Movie:** Stores movie details (`Movie_ID`, `Movie_Name`, `Genre`).
* **Rating:** Stores movie ratings given by users (`Rating_ID`, `User_ID`, `Movie_ID`, `Rating`).

*Note: These are proposed design entities. The current prototype uses movie metadata from a CSV file and does not yet implement user accounts or a ratings database.*

## Tech Stack & Libraries

* **Programming Language:** Python.
* **Data Manipulation:** Pandas, NumPy.
* **Machine Learning:** Scikit-learn.
* **Frontend:** Streamlit.
* **Dataset Format:** CSV.

# Development Pipeline

* **Programming Fundamentals:** Python basics, variables, loops, functions, conditions, lists, dictionaries, tuples and sets.
* **Data Collection:** Preparing movie information, genres, ratings and descriptions.
* **Data Preprocessing:** Handling missing values, duplicate records and preparing text data.
* **Exploratory Data Analysis (EDA):** Analysing movie genres, ratings and dataset information.
* **Feature Construction:** Combining movie genres and plot descriptions into a single text feature.
* **TF-IDF Vectorization:** Converting movie descriptions into numerical vectors.
* **Cosine Similarity:** Measuring similarity between movies.
* **Recommendation Engine:** Ranking and suggesting movies similar to the selected title.
* **Frontend Development:** Building an interactive web interface using Streamlit.

# Future Enhancements

* Expand the movie dataset.
* Add user accounts and rating functionality.
* Implement Collaborative Filtering.
* Explore Hybrid Recommendation techniques.
* Improve the user interface and recommendation experience.

# Current Implementation

The current prototype is developed using Python and uses a local CSV dataset containing 10 movies.

The recommendation engine currently performs the following operations:

- Loads movie information using Pandas.
- Checks and preprocesses the dataset.
- Combines movie genres and plot overviews into a single `tags` feature.
- Converts text data into numerical vectors using TF-IDF.
- Calculates movie similarity using Cosine Similarity.
- Accepts a movie title from the user.
- Displays the top 5 similar movie recommendations.
- Validates the entered movie title and handles invalid inputs.

The recommendation engine is currently implemented as a Python program. The Streamlit interface is planned for the next development stage.

# Project Structure

```text
Movie_Recommendatio_system/
│
├── movies.csv          # Movie dataset
├── recommender.py      # Recommendation engine
├── app.py              # Planned Streamlit interface
├── requirements.txt    # Required Python libraries
├── README.md           # Project documentation
└── .gitignore          # Git ignored files
```

# Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/NeevAhirwar/Movie-Recommendation-system.git
```

### 2. Open the Project Folder

```bash
cd Movie_Recommendatio_system
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Recommendation Engine

```bash
python recommender.py
```

### 5. Enter a Movie Name

Enter a movie title available in the dataset when prompted. The system will display five similar movie recommendations.

# Learning Outcomes

Through this project, I am learning and applying:

- Python programming and functions.
- Data handling and preprocessing using Pandas.
- Exploratory Data Analysis (EDA).
- Text processing and feature extraction.
- TF-IDF vectorization.
- Cosine Similarity.
- Basic machine learning concepts.
- Git and GitHub for project version control.

# Future Development Plan

**Current Stage:** Basic Recommendation Engine

**Next Stage:** Streamlit-based interactive website.

**Later Enhancements:** Larger movie dataset, movie posters, genre filters, additional movie details and improved recommendation techniques.

-----
**Project Status:** Under Development

