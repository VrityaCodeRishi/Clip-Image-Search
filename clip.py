## This is my original code I used initially for testing.

# import torch
# from transformers import CLIPProcessor, CLIPModel
# from PIL import Image
# import chromadb
# from chromadb.config import Settings
# import os


# model_name = "openai/clip-vit-large-patch14-336"
# model = CLIPModel.from_pretrained(model_name)
# processor = CLIPProcessor.from_pretrained(model_name)

# client = chromadb.PersistentClient(path="./chroma_db")
# collection = client.get_or_create_collection(name="images")

# image_folder = "images"
# image_files = [f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.png', '.jpeg'))]

# for idx, image_file in enumerate(image_files):
#     image = Image.open(os.path.join(image_folder, image_file))
#     inputs = processor(images=[image], return_tensors="pt")
#     outputs = model.get_image_features(**inputs)
#     embedding = outputs[0].detach().cpu().numpy().flatten().tolist()
    
#     collection.add(
#         ids=[str(idx)],
#         embeddings=[embedding],
#         metadatas=[{"filename": image_file}]
#     )


# query_text = "People playing football"

# text_inputs = processor(text=[query_text], return_tensors="pt")
# text_outputs = model.get_text_features(**text_inputs)
# text_embedding = model.get_text_features(**text_inputs)[0].detach().cpu().numpy().flatten().tolist()

# results = collection.query(
#     query_embeddings=[text_embedding],
#     n_results=1
# )

# print(f"Query: {query_text}\n")
# print(f"Found {len(results['ids'][0])} matches:\n")
# for idx, id in enumerate(results['ids'][0]):
#     print(f"{idx}. {results['metadatas'][0][idx]['filename']}")

import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import chromadb
import os

model = None
processor = None
collection = None

def initialize_model(model_name="openai/clip-vit-large-patch14-336"):
    """Initialize CLIP model and processor"""
    global model, processor
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    return model, processor

def initialize_chromadb(db_path="./chroma_db", collection_name="images"):
    """Initialize ChromaDB connection"""
    global collection
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(name=collection_name)
    return collection

def index_images(image_folder="images"):
    """Index all images in the specified folder into ChromaDB"""
    if model is None or processor is None or collection is None:
        raise ValueError("Model and ChromaDB not initialized. Call initialize_model() and initialize_chromadb() first.")
    
    image_files = [f for f in os.listdir(image_folder)]
    
    indexed_count = 0
    for idx, image_file in enumerate(image_files):
        try:
            image_path = os.path.join(image_folder, image_file)
            image = Image.open(image_path)
            
            inputs = processor(images=image, return_tensors="pt")
            with torch.no_grad():
                outputs = model.get_image_features(**inputs)
                embedding = outputs[0].detach().cpu().numpy().flatten().tolist()
            
            collection.add(
                ids=[str(idx)],
                embeddings=[embedding],
                metadatas=[{"filename": image_file}]
            )
            indexed_count += 1
        except Exception as e:
            print(f"Error indexing {image_file}: {e}")
            continue
    
    return indexed_count

def search_images(query_text, n_results=1):
    """Search for images based on text query"""
    if model is None or processor is None or collection is None:
        raise ValueError("Model and ChromaDB not initialized. Call initialize_model() and initialize_chromadb() first.")
    
    text_inputs = processor(text=[query_text], return_tensors="pt")
    with torch.no_grad():
        text_outputs = model.get_text_features(**text_inputs)
        text_embedding = text_outputs[0].detach().cpu().numpy().flatten().tolist()
    
    results = collection.query(
        query_embeddings=[text_embedding],
        n_results=n_results,
    )
    
    image_results = []
    for idx, image_id in enumerate(results['ids'][0]):
        image_results.append({
            'id': image_id,
            'filename': results['metadatas'][0][idx]['filename'],
            'distance': results['distances'][0][idx],
            'similarity': 1 - results['distances'][0][idx]
        })
    
    return image_results
