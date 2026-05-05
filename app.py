# app.py
import streamlit as st
import tempfile
import os
import sys
from pathlib import Path

current_file_path = Path(__file__).resolve()
project_root = current_file_path.parent
sys.path.append(str(project_root))

from src.gallery import TurtleGallery
from src.predictor import SeaTurtlePredictor
from src.image_ops import process_streamlit_upload
from src.utils import calibrate_score

@st.cache_resource(show_spinner="Yapay Zeka Motoru Yükleniyor...")
def load_system():
    m_path = str(project_root / "checkpoints" / "best_model(%89).pth")
    map_path = str(project_root / "class_mapping.json")
    gal_path = str(project_root / "gallery.pt")
    
    # Veri ve Yapay Zeka birleştiriliyor
    gallery = TurtleGallery(mapping_path=map_path, gallery_path=gal_path, device="cpu")
    predictor = SeaTurtlePredictor(model_path=m_path, gallery=gallery, device="cpu")
    return predictor

def main():
    st.set_page_config(page_title="Sea Turtle Re-ID", page_icon="🐢", layout="wide")
    st.title("🐢 Deniz Kaplumbağası Birey Tanıma Sistemi")
    st.divider()

    predictor = load_system()

    # --- YÖNETİCİ PANELİ ---
    st.sidebar.markdown("### ⚙️ Yönetici Paneli")
    delete_id = st.sidebar.text_input("Silinecek Birey ID:")
    if st.sidebar.button("Kayıttan Sil"):
        if delete_id:
            with st.spinner("Temizleniyor..."):
                # Silme işlemini doğrudan Gallery Sınıfından çağırıyoruz! (SRP)
                success = predictor.gallery.delete_record(delete_id)
                if success:
                    st.sidebar.success(f"'{delete_id}' silindi!")
                    st.cache_resource.clear()
                    st.rerun()
                else:
                    st.sidebar.error("Sistemde bulunamadı.")
    
    # --- ANA İŞLEM ---
    uploaded_file = st.file_uploader("Görsel Yükleyin", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        col1, col2 = st.columns([1, 2]) 
        pil_image = process_streamlit_upload(uploaded_file)
        
        with col1:
            st.image(pil_image, caption="Yüklenen Görsel", width=350)

        with col2:
            st.markdown("### 🔍 Top-3 Aday")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                pil_image.save(tmp.name)
                tmp_path = tmp.name
                
            with st.spinner("Taranıyor..."):
                results = predictor.predict_top_k(tmp_path, k=3)
            
            if not results:
                return

            for i, (identity, raw_score) in enumerate(results):
                cal_score = calibrate_score(raw_score, predictor.threshold) 
                
                if i == 0: 
                    if raw_score >= predictor.threshold:
                        st.success(f"🥇 **Eşleşme: {identity}**")
                        st.progress(cal_score / 100, text=f"Güven Skoru: %{cal_score:.1f}")
                    else:
                        st.warning("⚠️ **Kayıtsız Birey**")
                        new_id = st.text_input("Yeni Kaplumbağa ID:")
                        if st.button("Sisteme Kaydet"):
                            if new_id:
                                predictor.register_new_turtle(tmp_path, new_id)
                                st.success("Eklendi.")
                                st.cache_resource.clear()
                                st.rerun()
                        st.write("---")
                        st.write(f"**1. Olası Aday:** {identity} (Benzerlik: %{cal_score:.1f})")
                else:
                    st.write(f"**{i+1}. Olası Aday:** {identity} (Benzerlik: %{cal_score:.1f})")
            
            try:
                os.remove(tmp_path)
            except:
                pass

if __name__ == "__main__":
    main()