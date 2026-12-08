# MovieRec AI

A simple movie recommendation system based on
movie genres and user ratings.

## Technologies

- Python
- Pandas
- Scikit-learn
- TF-IDF
- Cosine Similarity
- Streamlit

## Team Members

- Fazliddin Fayzullaev (U2310080)
- Ali Emirveliyev (U2310075)
- Izzatbek Ashurov (U2310038)
- Saidakbar Alisherov (U2310028)

## Experimental Results

| Method | Hit Rate@5 | Precision@5 |
|---|---:|---:|
| Popularity-Based | 76.86% | 37.19% |
| Content-Based | 10.74% | 2.31% |
| Hybrid | 22.31% | 6.94% |

## Run the Application

pip install -r requirements.txt

streamlit run app.py

## Dataset

MovieLens Latest Small Dataset by GroupLens.

https://grouplens.org/datasets/movielens/latest/

The transformed dataset is distributed under
the original MovieLens license conditions.

Citation: Harper and Konstan (2015).
The MovieLens Datasets: History and Context.

https://doi.org/10.1145/2827872
