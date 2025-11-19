from fastapi import FastAPI
import nltk, pickle as pk, pandas as pd
import os

# path = "E:\\python_projects\\nepali_news_classification\\NLTK_data"
path = os.path.join(os.path.dirname(__file__), "NLTK_data")
nltk.download("stopwords", download_dir=path)
nltk.data.path.append(path)
from nltk.corpus import stopwords

app = FastAPI()


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.get("/news_predict/")
def read_item(news: str):
    sw = stopwords.words("nepali")
    path1 = os.path.join(os.path.dirname(__file__),"news_classifier.pickle")
    with open(path1, "rb") as f:
        model = pk.load(f)
    order = {
        0: "literature",
        1: "film",
        2: "accidents",
        3: "health",
        4: "politics",
        5: "wealth",
        6: "opinion",
        7: "corporate",
        8: "entertainment",
        9: "finance",
        10: "science_technology",
        11: "society",
        12: "tourism",
        13: "interview",
        14: "sports",
        15: "auto",
        16: "migration",
        17: "national",
    }
    news = [i for i in news.split() if i not in sw]
    news = " ".join(news)
    df = {"text": [news]}
    result = model.predict(df["text"])
    df = pd.DataFrame(result, columns=["cat_num"])
    df["category"] = df["cat_num"].map(order)
    return {"category": df["category"][0]}
