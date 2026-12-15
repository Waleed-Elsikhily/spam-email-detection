Spam Email Detection

A Streamlit web app that classifies an email message as **spam** or **ham** (legitimate) using Natural Language Processing and a Support Vector Machine.

##  Project Description
 This project trains a text classifier that reads the body of an email and predicts whether it is spam.

The user pastes an email into the web interface, the text is cleaned with an NLP pipeline, and a trained TF-IDF + Linear SVM model returns the result (**SPAM** or **HAM**) together with the preprocessed text the model actually saw.



##  Live Demo

[Open the deployed app](https://YOUR-APP-NAME.streamlit.app)  



##  Run Locally

**You need:** [Python 3.9 – 3.13](https://www.python.org/downloads/) installed (tick **"Add Python to PATH"** during setup) and an internet connection.

**1. Download the project**

On the GitHub page click **Code → Download ZIP**, then unzip it.
(If you use Git: `git clone https://github.com/<your-username>/<your-repo-name>.git`)

**2. Open a terminal inside the project folder**

Open the unzipped folder (the one that contains `app.py`), click on the address bar at the top, type `cmd` and press **Enter**.

**3. Create and activate a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate
```

**4. Install the libraries**

```bash
pip install -r requirements.txt
```

**5. Run the app**

```bash
streamlit run app.py
```

Your browser opens automatically. If it doesn't, go to http://localhost:8501.

> The first start downloads a few small NLTK files, so it may take a few seconds. Press `Ctrl + C` in the terminal to stop the app.

## Use the model from Python

```python
from model.predict import inference

result = inference("Congratulations! You won a free prize, click now!")
print(result["label"])   # "spam" or "ham"
```

##  Dataset

- **File:** `email_origin.csv` 
- **Size:** 6,048 raw emails (full headers + body), no missing values, no duplicates.
- **Columns:** `origin` (raw email text) and `label` (`0` = ham, `1` = spam).
- **Class balance:** 4,151 ham (68.6%) and 1,897 spam (31.4%).


