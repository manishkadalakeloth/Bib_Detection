import streamlit as st
import mysql.connector
from PIL import Image, ImageOps
import os
import time
import zipfile
import io

# ==============================
# PAGE CONFIG & STYLING
# ==============================
st.set_page_config(
    page_title="Race Photo Finder", 
    page_icon="🏃‍♂️", 
    layout="wide"
)

def add_custom_css():
    st.markdown("""
    <style>
        /* GLOBAL FONT & BACKGROUND */
        .stApp {
            background: linear-gradient(to bottom right, #f8f9fa, #e9ecef);
        }
        
        /* TITLE STYLING */
        .title-text {
            font-family: 'Helvetica Neue', sans-serif;
            font-size: 3rem;
            font-weight: 800;
            background: -webkit-linear-gradient(45deg, #FF416C, #FF4B2B);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 0px;
        }
        .subtitle-text {
            text-align: center;
            color: #6c757d;
            font-size: 1.1rem;
            margin-bottom: 2rem;
        }

        /* IMAGE HOVER EFFECTS */
        [data-testid="stImage"] img {
            border-radius: 12px;
            transition: transform 0.3s ease, box-shadow 0.3s ease;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            cursor: pointer;
        }
        [data-testid="stImage"] img:hover {
            transform: scale(1.02);
            box-shadow: 0 12px 24px rgba(0,0,0,0.2);
            z-index: 10;
        }

        /* INPUT FIELD STYLING */
        .stTextInput > div > div > input {
            border-radius: 25px;
            padding: 10px 20px;
            border: 2px solid #eee;
            transition: border-color 0.3s;
            text-align: center;
            font-size: 1.2rem;
        }
        .stTextInput > div > div > input:focus {
            border-color: #FF416C;
            box-shadow: 0 0 0 2px rgba(255, 65, 108, 0.2);
        }

        /* BUTTON STYLING */
        div.stButton > button {
            background: linear-gradient(45deg, #FF4B2B, #FF416C);
            color: white;
            border: none;
            padding: 0.6rem 1rem;
            border-radius: 50px;
            font-weight: 600;
            letter-spacing: 0.5px;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(255, 65, 108, 0.3);
        }
        div.stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(255, 65, 108, 0.5);
            background: linear-gradient(45deg, #FF416C, #FF4B2B);
        }
        div.stButton > button:active {
            transform: translateY(1px);
        }

        /* DOWNLOAD ZIP BUTTON SPECIFIC - Make it Green */
        .download-zip-btn button {
            background: linear-gradient(45deg, #11998e, #38ef7d) !important;
            box-shadow: 0 4px 15px rgba(56, 239, 125, 0.3) !important;
        }

        /* INDIVIDUAL DOWNLOAD BUTTON SPECIFIC */
        [data-testid="stDownloadButton"] > button {
            background: #fff !important;
            color: #333 !important;
            border: 1px solid #ddd !important;
            box-shadow: none !important;
        }
        [data-testid="stDownloadButton"] > button:hover {
            background: #f8f9fa !important;
            border-color: #ccc !important;
        }
    </style>
    """, unsafe_allow_html=True)

add_custom_css()

# ==============================
# DATABASE CONFIGURATION
# ==============================
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',          
    'password': 'root@1234',  
    'database': 'race_timing_db'
}

def get_db_connection():
    """Connect to the MySQL database."""
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except mysql.connector.Error as e:
        st.error(f"Error connecting to database: {e}")
        return None

def get_images_for_bib(bib_number):
    """Query the database for all image paths associated with a bib."""
    conn = get_db_connection()
    if not conn:
        return []
    
    paths = []
    try:
        cursor = conn.cursor()
        query = "SELECT original_image_path FROM bib_detections WHERE bib_number = %s"
        cursor.execute(query, (bib_number,))
        rows = cursor.fetchall()
        for row in rows:
            paths.append(row[0])
    except mysql.connector.Error as e:
        st.error(f"Database query error: {e}")
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()
    return paths

def load_and_orient_image(path):
    """Loads an image and fixes its orientation based on EXIF data."""
    try:
        if not os.path.exists(path):
            return None
        image = Image.open(path)
        image = ImageOps.exif_transpose(image)
        return image
    except Exception as e:
        print(f"Error loading image {path}: {e}")
        return None

def create_zip_of_images(image_paths):
    """Creates an in-memory zip file of the images."""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in image_paths:
            if os.path.exists(path):
                file_name = os.path.basename(path)
                zf.write(path, arcname=file_name)
    return zip_buffer.getvalue()

# ==============================
# UI LOGIC & STATE
# ==============================
if 'searched_bib' not in st.session_state:
    st.session_state.searched_bib = ""
if 'found_paths' not in st.session_state:
    st.session_state.found_paths = []

# ==============================
# UI LAYOUT
# ==============================

# 1. Hero Section
st.markdown('<h1 class="title-text">🏃‍♂️ Race Photo Finder</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">Find your best moments from the race track instantly.</p>', unsafe_allow_html=True)

st.write("") 

# 2. Search Area
# We use columns to center the form
c1, c2, c3 = st.columns([1, 2, 1])

with c2:
    with st.container():
        # Using st.form prevents the "Press Enter to Apply" issue
        with st.form(key='search_form', clear_on_submit=False):
            bib_input = st.text_input(
                "Enter Bib Number", 
                placeholder="e.g., 10523", 
                label_visibility="collapsed",
                value=st.session_state.searched_bib
            )
            
            st.write("") 
            
            # Layout for Search Button and (Conditional) Zip Button
            b_col1, b_col2 = st.columns([1, 1])
            
            with b_col1:
                search_clicked = st.form_submit_button("Find My Photos", use_container_width=True)

# 3. Logic
if search_clicked and bib_input:
    st.session_state.searched_bib = bib_input
    with st.spinner(f"🔍 Scanning database for Bib #{bib_input}..."):
        time.sleep(0.3) # UI Polish
        paths = get_images_for_bib(bib_input)
        st.session_state.found_paths = paths
        
    if not paths:
        st.toast(f"No photos found for Bib #{bib_input}", icon="⚠️")
    else:
        st.toast(f"Found {len(paths)} photos.", icon="✅")

# 4. Display Results (Using Persistent State)
if st.session_state.found_paths and st.session_state.searched_bib == bib_input:
    paths = st.session_state.found_paths
    
    # --- DOWNLOAD ALL BUTTON AREA ---
    # We place this here so it appears "beside/below" the search area
    # using the same column structure for alignment
    d1, d2, d3 = st.columns([1, 2, 1])
    with d2:
        # Generate Zip
        zip_data = create_zip_of_images(paths)
        
        # Use a container to style the zip button
        st.markdown('<div class="download-zip-btn">', unsafe_allow_html=True)
        st.download_button(
            label=f"📦 Download All {len(paths)} Photos (ZIP)",
            data=zip_data,
            file_name=f"Bib_{st.session_state.searched_bib}_Photos.zip",
            mime="application/zip",
            use_container_width=True
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    if not paths:
        st.markdown(f"""
            <div style='text-align: center; color: #666; padding: 2rem;'>
                <h3>No photos found matching Bib #{st.session_state.searched_bib}</h3>
                <p>Try checking the number or searching for a partial match.</p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"<h3 style='text-align:center; color:#444;'>Gallery</h3>", unsafe_allow_html=True)
        st.write("")
        
        # Grid Layout
        cols = st.columns(3)
        
        for idx, img_path in enumerate(paths):
            img_obj = load_and_orient_image(img_path)
            
            if img_obj:
                col_index = idx % 3
                with cols[col_index]:
                    # The image
                    st.image(
                        img_obj, 
                        use_container_width=True, 
                        caption=f"Photo {idx + 1}"
                    )
                    
                    # Individual Download Button
                    try:
                        with open(img_path, "rb") as file:
                            st.download_button(
                                label="Download High-Res",
                                data=file,
                                file_name=os.path.basename(img_path),
                                mime="image/jpeg",
                                key=f"dl_{idx}",
                                use_container_width=True
                            )
                    except:
                        pass
                    
                    st.write("") # Margin bottom
                    st.write("")
            else:
                st.error(f"Could not load image file: {img_path}")

elif search_clicked and not bib_input:
    st.toast("Please enter a bib number first.", icon="ℹ️")