from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()

# Initial inputs
inputs = [
    "How to generate leads for my business?",
    "Best way to create marketing funnels",
    "How can I improve conversions?",
    "Tips for social media marketing",
    "How to build landing pages?"
]

vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform(inputs)

# -------- Request Models --------
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    query: str
    best_match: str
    similarity_score: float

# -------- Routes --------
@app.get("/")
def home():
    return {"message": "API running"}

@app.post("/match", response_model=QueryResponse)
def find_best_match(request: QueryRequest):
    query_vector = vectorizer.transform([request.query])
    similarities = cosine_similarity(query_vector, vectors)
    best_index = similarities.argmax()

    return {
        "query": request.query,
        "best_match": inputs[best_index],
        "similarity_score": float(similarities[0][best_index])
    }

class InputsRequest(BaseModel):
    inputs: list[str]

@app.post("/update-inputs")
def update_inputs(data: InputsRequest):
    global inputs, vectors, vectorizer
    inputs = data.inputs
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(inputs)
    return {"message": "Inputs updated"}