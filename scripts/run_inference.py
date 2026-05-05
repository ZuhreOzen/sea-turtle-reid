# scripts/run_inference.py
import os
import sys
from pathlib import Path
import random

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.gallery import TurtleGallery
from src.predictor import SeaTurtlePredictor
from src.utils import calibrate_score

def main():
    test_dir = project_root / "presentation_set_cropped"
    model_path = project_root / "checkpoints" / "best_model(%89).pth"
    mapping_path = project_root / "class_mapping.json"
    gallery_file = project_root / "gallery.pt"
    data_dir = project_root / "cropped_heads" 
    
    # Yeni mimari ile Dependency Injection (Bağımlılık Enjeksiyonu)
    gallery = TurtleGallery(mapping_path=str(mapping_path), gallery_path=str(gallery_file), device="cpu")
    predictor = SeaTurtlePredictor(model_path=str(model_path), gallery=gallery, device="cpu")
    
    if gallery.embeddings is None:
        predictor.build_gallery_from_dataset(data_dir=str(data_dir))
        
    all_images = [
        os.path.join(r, file) for r, d, f in os.walk(test_dir) 
        for file in f if file.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]
                
    if not all_images:
        return
        
    sample_images = random.sample(all_images, min(10, len(all_images)))
    
    print("\n--- Canlı Tahmin Sonuçları ---")
    for img_path in sample_images:
        filename = os.path.basename(img_path)
        
        # Sadece 1 tahmin istiyoruz (predict ile aynı mantık)
        results = predictor.predict_top_k(img_path, k=1) 
        if not results:
            continue
            
        identity, raw_score = results[0]
        display_score = calibrate_score(raw_score, predictor.threshold)
        
        if raw_score >= predictor.threshold:
            print(f"Resim: {filename:15} | Tahmin: {identity:10} | Güven Skoru: %{display_score:.2f}")
        else:
            print(f"Resim: {filename:15} | Tahmin: Unknown    | (En yakın: {identity}, Skor: %{display_score:.2f})")

if __name__ == "__main__":
    main()