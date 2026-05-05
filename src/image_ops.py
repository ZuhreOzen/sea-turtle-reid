# src/image_ops.py
import os
from PIL import Image
from src.preprocessor import TurtlePreprocessor

def prepare_image_for_inference(image_path, device=None):
    """
    Tek bir fotoğrafı yükler, deterministik olarak işler
    ve modele hazır tensör döndürür.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
    try:
        # Preprocessor is_train=False ile rotasyon/jitter kapanır
        preprocessor = TurtlePreprocessor(is_train=False) 
        
        with Image.open(image_path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # [C, H, W] -> [1, C, H, W]
            tensor = preprocessor(img).unsqueeze(0)
            return tensor.to(device)
            
    except Exception as e:
        print(f"Hata: {image_path} işlenirken sorun oluştu: {str(e)}")
        return None
    

def process_streamlit_upload(uploaded_file):
    """
    Streamlit'in BytesIO nesnesini alır, RGBA/RGB kontrolünden geçirir
    ve PIL Image formatında döndürür. Modelin inference pipeline'ı için hazırdır.
    """
    try:
        # RAM'deki byte verisini doğrudan PIL ile aç
        img = Image.open(uploaded_file)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        return img
    except Exception as e:
        print(f"Görsel okuma hatası: {str(e)}")
        return None