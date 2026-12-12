# MovieRec AI — Movie Recommendation System

**Online demo:** [MovieRec AI](https://movierec-ai-project.streamlit.app/)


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
