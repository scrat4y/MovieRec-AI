# MovieRec AI — Movie Recommendation System

An educational AI team project for Artificial Intelligence (SOC4040), Fall 2026, Inha University in Tashkent.

MovieRec AI helps users find movies to watch. Select a movie you like, and the app recommends up to five movies using genre similarity, ratings and popularity. Each recommendation displays its title, genres, average rating and genre similarity.

**Online demo:** [MovieRec AI](https://movierec-ai-project.streamlit.app/)

## Team members

| Name | Student ID | Assigned responsibility |
|---|---|---|
| Fazliddin Fayzullaev | U2310080 | Project coordination and recommendation model |
| Ali Emirveliyev | U2310075 | Streamlit interface and deployment |
| Izzatbek Ashurov | U2310038 | Dataset preparation and visualization |
| Saidakbar Alisherov | U2310028 | Evaluation, documentation and presentation |

## Dataset

We use the [MovieLens Latest Small dataset](https://grouplens.org/datasets/movielens/latest/) provided by GroupLens. The original dataset contains 9,742 movies, 100,836 ratings and 610 users. After cleaning and removing movies without listed genres, the catalog contains 9,708 movies. The processed catalog contains movie IDs, titles, genres, average ratings and rating counts.

The dataset is an existing public dataset, not data collected by the team. We use it for this educational project under its original license conditions. See `DATASET_LICENSE.txt` for the original dataset terms.

## Methodology

1. Clean the movie and rating data and calculate rating statistics.
2. Convert genres to numerical vectors using TF-IDF. Calculate cosine similarity between the selected movie and candidate movies.
3. Build three features: genre similarity, normalized weighted rating and normalized log popularity.
4. Train a logistic regression ranking model implemented with NumPy, using sigmoid, binary cross-entropy and gradient descent. The model was trained for 1,000 epochs with a learning rate of 0.5.
5. Compare eight recommendation approaches and select the final model using validation results.
6. Save the trained parameters and TF-IDF matrix, then load them in the Streamlit application without retraining.

The app excludes the selected movie and movies with zero genre similarity, then ranks the remaining movies by the trained model score.

## Experimental results

Users were divided into four groups: feature statistics (244 users), model training (122), validation (122) and final testing (122). Each evaluation uses a liked movie as input and checks recommendations against other known liked movies (ratings of 4 or higher). All methods use the same evaluation cases within each split.

- **Hit Rate@5:** fraction of evaluation cases with at least one known liked movie in the top five.
- **Precision@5:** average fraction of the five recommendations that are known liked movies.
- **Genre Relevance@5:** average cosine genre similarity across the top five (expressed as a percentage below).

### Final test results

| Method | Hit Rate@5 | Precision@5 | Genre Relevance@5 |
|---|---:|---:|---:|
| Popularity | 77.69% | 37.19% | 23.68% |
| Content | 21.49% | 5.29% | 98.55% |
| Hybrid 90/10 | 28.93% | 8.10% | 98.54% |
| Hybrid 80/20 | 29.75% | 8.43% | 98.51% |
| Hybrid 70/30 | 33.06% | 9.26% | 98.43% |
| Hybrid 50/50 | 38.02% | 10.91% | 98.07% |
| Hybrid 30/70 | 49.59% | 17.52% | 94.44% |
| **Logistic Regression** | **71.90%** | **34.21%** | **47.42%** |

![Final test results](final_test_results.png)

Logistic Regression was selected on the validation set because it achieved the highest Precision@5 (32.30%) among the methods that use the selected movie. It also achieved 71.31% Hit Rate@5 on validation. On the final test, popularity alone had higher hit rate and precision, but Logistic Regression had higher genre relevance and uses the selected movie as an input. It is a trade-off, not the winner on every metric.

Training loss decreased from 0.6931 to 0.3735. The saved model was reloaded and its Matrix recommendations were verified against the original model in the notebook.

![Training loss](training_loss.png)

### Limitations

- The model uses genre information rather than plot descriptions or detailed personal preferences.
- Popularity has the largest learned coefficient; recommendations may favor well-known movies. The weighted-rating coefficient is negative in this trained model.
- Unrated movies were used as sampled negative examples for training. An unrated movie is not necessarily disliked.
- The final test users were also used in the earlier baseline experiment, so the final test is not a completely untouched test set across the whole project.
- Offline results based on recorded likes are not a direct measure of real user satisfaction.

## How to run locally (Windows)

### First-time setup

1. Install Python (Python 3.12, 64-bit, is recommended): https://www.python.org/downloads/windows/
2. Download this repository using **Code → Download ZIP** and extract it.
3. Open the extracted folder containing `app.py` and `requirements.txt`. Type `cmd` in the File Explorer address bar and press Enter.
4. Run these commands in Command Prompt:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser if it does not open automatically. Select a movie and click **Get Recommendations**. Keep the command window open while using the app. Press `Ctrl+C` to stop the server.

### Run again later

Open Command Prompt in the same project folder and run:

```cmd
.venv\Scripts\activate.bat
python -m streamlit run app.py
```

Internet access is needed to download the project and install the dependencies. The local application does not need an external API or internet access for recommendations once installed. No GPU is required. If port 8501 is busy, use `python -m streamlit run app.py --server.port 8502`.

If `requirements.txt` or `app.py` cannot be found, check the current folder with `dir`. If there is another extracted folder inside it, open that folder first.


## Repository Structure

```text
MovieRec-AI/
├── app.py                      # Streamlit web application
├── MovieRec_AI.ipynb           # Data preparation, model training and evaluation
├── requirements.txt            # Required Python libraries
│
├── movies_cleaned.csv          # Cleaned movie dataset
├── trained_model.npz           # Trained model weights, bias and features
├── tfidf_matrix.npz            # Precomputed TF-IDF matrix
│
├── experimental_results.csv    # Initial experimental results
├── algorithm_comparison.png    # Initial algorithm comparison chart
├── validation_results.csv      # Validation results
├── validation_comparison.png   # Validation comparison chart
├── final_test_results.csv      # Final model evaluation results
├── final_test_results.png      # Final model comparison chart
├── model_parameters.csv        # Learned model coefficients
├── training_loss.png           # Logistic regression training loss
│
├── DATASET_LICENSE.txt         # Original MovieLens dataset license
└── README.md                   # Project overview and setup instructions
```

For local deployment, keep `app.py`, `requirements.txt`,
`movies_cleaned.csv`, `trained_model.npz`, and `tfidf_matrix.npz`
in the same directory.

The application loads the pre-trained model directly without
retraining. The `MovieRec_AI.ipynb` notebook is used to reproduce
data preparation, model training, and evaluation experiments.
```


For local inference, keep `app.py`, `requirements.txt`, `movies_cleaned.csv`, `trained_model.npz` and `tfidf_matrix.npz` together in the same folder. The notebook is used for reproducing the training and experiments, not for running the demo.

## Team Collaboration

All team members worked together during group meetings using a shared laptop. Therefore, most project changes and GitHub commits were made through a single GitHub account. However, each team member contributed to the development, implementation, testing, or documentation of the project according to their assigned responsibilities.

## Tools and reuse disclosure

- **Reused:** MovieLens dataset, Python, NumPy, Pandas, Matplotlib, SciPy, scikit-learn (TF-IDF and cosine similarity), Google Colab and Streamlit.
- **Project-specific implementation:** preprocessing, feature engineering, NumPy logistic regression training loop, recommendation ranking, evaluation and Streamlit integration. No pretrained logistic regression model was used.
- **AI assistance:** ChatGPT was used to help develop and debug code and draft documentation.

## Reference

Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems, 5(4). https://doi.org/10.1145/2827872
