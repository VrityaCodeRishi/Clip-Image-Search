## UI code I generated from cursor for our backend we wrote

import streamlit as st
import requests
from PIL import Image
import os

st.set_page_config(page_title="CLIP Image Search", layout="wide")

# API endpoint
API_URL = "http://localhost:8000"

# Title
st.title("🔍 CLIP Image Search")
st.markdown("Enter a text description to find matching images")

# Initialize session state for current results
if 'current_results' not in st.session_state:
    st.session_state.current_results = None
if 'current_query' not in st.session_state:
    st.session_state.current_query = ""

# Search input
query = st.text_input("Search for images:", placeholder="e.g., People playing football, a cat, sunset...")

# Number of results
n_results = st.slider("Number of results:", 1, 10, 5)

# Search button
if st.button("Search", type="primary"):
    if query:
        try:
            # Call API
            response = requests.post(
                f"{API_URL}/search",
                json={"query": query, "n_results": n_results}
            )
            response.raise_for_status()
            data = response.json()
            
            # Store current results
            st.session_state.current_results = data['results']
            st.session_state.current_query = query
            
            st.success(f"Found {len(data['results'])} results!")
            
        except requests.exceptions.RequestException as e:
            st.error(f"Error connecting to API: {e}")
            st.info("Make sure the FastAPI server is running: `uvicorn api:app --reload`")
    else:
        st.warning("Please enter a search query")

# Display results
if st.session_state.current_results:
    st.subheader(f"Results for: '{st.session_state.current_query}'")
    
    # Image folder path
    image_folder = "images"
    
    # Display images in columns
    cols = st.columns(min(3, len(st.session_state.current_results)))
    
    for idx, result in enumerate(st.session_state.current_results):
        col_idx = idx % 3
        with cols[col_idx]:
            image_path = os.path.join(image_folder, result['filename'])
            
            if os.path.exists(image_path):
                # Display image
                img = Image.open(image_path)
                st.image(img, caption=result['filename'], use_container_width=True)
                
                # Display similarity score
                st.caption(f"Similarity: {result['similarity']:.2%}")
            else:
                st.error(f"Image not found: {result['filename']}")