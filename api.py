from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import pickle
from math import floor
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from heapq import nlargest
from joblib import load
import os

app = FastAPI(title="Recommendation API")

# -----------------------------
# Charger les données au démarrage
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "src")

articles = pd.read_pickle(os.path.join(DATA_DIR, "articles_embeddings.pickle"))  # embeddings des articles
users = pd.read_pickle(os.path.join(DATA_DIR, "users.pickle"))        # DataFrame avec click_article_id

# Charger le modèle compressé
model = load(os.path.join(DATA_DIR, "model_svd.joblib"))                                      # modèle collaborative filtering

# -----------------------------
# Fonctions de recommandation
# -----------------------------
def contentBasedRecommendArticle(articles, users, user_id, n=5):
    if user_id not in users.index:
        return f"Utilisateur {user_id} inconnu"
    
    articles_read = users['click_article_id'].loc[user_id]

    if len(articles_read) == 0:
        return "L'utilisateur n'a lu aucun article"

    articles_read_embedding = articles.loc[articles_read]
    articles_left = articles.drop(articles_read, errors='ignore')
    matrix = cosine_similarity(articles_read_embedding, articles_left)

    rec = []
    for i in range(n):
        coord_x = floor(np.argmax(matrix) / matrix.shape[1])
        coord_y = np.argmax(matrix) % matrix.shape[1]
        rec.append(int(articles_left.index[coord_y]))
        matrix[coord_x][coord_y] = 0

    return rec

def collaborativeFilteringRecommendArticle(model, articles, users, user_id, n=5):
    if user_id not in users.index:
        return f"Utilisateur {user_id} inconnu"
    
    index = list(articles.index)
    articles_read = users['click_article_id'].loc[user_id]
    for ele in articles_read:
        if ele in index:
            index.remove(ele)

    results = dict()
    for i in index:
        pred = model['algo'].predict(user_id, i)
        results[pred.iid] = pred.est

    return nlargest(n, results, key=results.get)

# -----------------------------
# Request body
# -----------------------------
class RecommendRequest(BaseModel):
    user_id: int
    method: str  # "cb" ou "cf"
    n: int = 5

# -----------------------------
# Route principale
# -----------------------------
@app.post("/recommend")
def recommend(request: RecommendRequest):
    if request.method == "cb":
        rec = contentBasedRecommendArticle(articles, users, request.user_id, request.n)
    elif request.method == "cf":
        rec = collaborativeFilteringRecommendArticle(model, articles, users, request.user_id, request.n)
    else:
        raise HTTPException(status_code=400, detail="Method must be 'cb' or 'cf'")

    return {"user_id": request.user_id, "method": request.method, "recommendations": rec}
