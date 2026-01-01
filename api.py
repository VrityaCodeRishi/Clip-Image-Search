from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from clip import initialize_model, initialize_chromadb, search_images, index_images

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    initialize_model()
    collection = initialize_chromadb()
    
    if collection.count() == 0:
        print("Collection is empty. Indexing images...")
        indexed_count = index_images()
        print(f"Indexed {indexed_count} images successfully!")
    else:
        print(f"Collection already has {collection.count()} images. Skipping indexing.")

class SearchRequest(BaseModel):
    query: str
    n_results: int = 1

class ImageResult(BaseModel):
    id: str
    filename: str
    similarity: float

class SearchResponse(BaseModel):
    results: list[ImageResult]
    query: str


@app.get("/")
def read_root():
    return {"message": "Welcome to the image search API"}

@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    results =search_images(request.query, request.n_results)
    image_results = [ImageResult(id=result['id'], filename=result['filename'], similarity=result['similarity']) for result in results]
    return SearchResponse(results=image_results, query=request.query)

@app.get("/health") 
def health_check():
    return {"status": "healthy"}


