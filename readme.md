# Next Word Prediction Using LSTM

A deep learning project that predicts the next word in a sequence using an LSTM (Long Short-Term Memory) neural network, trained on Shakespeare's *Hamlet*. Includes a Streamlit web app for real-time predictions.

## Project Overview

| Component | Details |
|-----------|---------|
| **Model** | Sequential LSTM with Embedding layer |
| **Dataset** | Shakespeare's *Hamlet* (NLTK Gutenberg corpus) |
| **Vocabulary** | ~4,818 unique words |
| **Max Sequence Length** | 14 tokens |
| **Framework** | TensorFlow / Keras |
| **Frontend** | Streamlit |

## Project Structure

```
PredictingNextWord/
├── app.py                 # Streamlit web application
├── experiments.ipynb      # Jupyter notebook with full training pipeline
├── hamlet.txt             # Raw text dataset
├── next_word_model.h5     # Trained LSTM model
├── tokenizer.pkl          # Saved tokenizer for text preprocessing
├── requirements.txt       # Python dependencies
└── readme.md              # Project documentation
```

## How It Works

### 1. Data Collection
The text of Shakespeare's *Hamlet* is loaded from the NLTK Gutenberg corpus and saved locally.

### 2. Data Preprocessing
- Text is lowercased and tokenized using Keras `Tokenizer`.
- N-gram input sequences are generated from each line of text.
- Sequences are padded to a uniform length of 14 tokens.
- Labels are one-hot encoded over the full vocabulary.
- Data is split into 80% training and 20% testing sets.

### 3. Model Architecture
```
Embedding (vocab_size=4818, embedding_dim=100)
    -> LSTM (150 units, return_sequences=True)
    -> Dropout (0.2)
    -> LSTM (100 units)
    -> Dense (4818 units, softmax activation)
```

- **Loss:** Categorical Crossentropy
- **Optimizer:** Adam
- **Callbacks:** EarlyStopping on validation loss (patience=10)

### 4. Training Results
- Trained for 50 epochs
- Final training accuracy: ~50.7%
- Final training loss: ~2.20

### 5. Deployment
A Streamlit app (`app.py`) lets users type a phrase and get the predicted next word in real-time.

## Getting Started

### Prerequisites
- Python 3.10+

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd PredictingNextWord

# Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### Run the Streamlit App

```bash
streamlit run app.py
```

Then open the URL shown in your terminal (usually `http://localhost:8501`).

### Retrain the Model

Open `experiments.ipynb` in Jupyter Notebook and run all cells sequentially. The trained model and tokenizer will be saved as `next_word_model.h5` and `tokenizer.pkl`.

## Dependencies

- tensorflow
- numpy
- pandas
- scikit-learn
- nltk
- streamlit
- matplotlib
- tensorboard
- scikeras

See `requirements.txt` for the full list.

## License

This project is for educational purposes.
