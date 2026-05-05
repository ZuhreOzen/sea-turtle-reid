# src/predictor.py
import torch
import torch.nn.functional as F
import os
from typing import List, Tuple
from tqdm import tqdm
from src.model import SeaTurtleModel
from src.image_ops import prepare_image_for_inference
from src.gallery import TurtleGallery

class SeaTurtlePredictor:
    """SADECE Yapay Zeka hesaplamaları yapar. (SRP)"""
    def __init__(self, model_path: str, gallery: TurtleGallery, device: str = None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.gallery = gallery
        self.threshold = 0.65  

        self.model = SeaTurtleModel(embedding_size=512)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval() 

    def build_gallery_from_dataset(self, data_dir: str):
        """Veri setini okur, parmak izlerini çıkarıp Gallery sınıfına 'al bunları kaydet' der."""
        print("Galeri inşa ediliyor...")
        embeddings_list, labels_list = [], []
        inverse_mapping = {v: k for k, v in self.gallery.class_mapping.items()}
        
        for identity in tqdm(os.listdir(data_dir), desc="Gallery Building"):
            id_path = os.path.join(data_dir, identity)
            if not os.path.isdir(id_path): continue
            
            class_idx = inverse_mapping.get(identity)
            if class_idx is None: continue
            
            class_embeddings = []
            for img_name in os.listdir(id_path):
                tensor = prepare_image_for_inference(os.path.join(id_path, img_name), self.device)
                if tensor is not None:
                    with torch.no_grad():
                        class_embeddings.append(self.model(tensor))
            
            if class_embeddings:
                mean_embedding = torch.mean(torch.cat(class_embeddings, dim=0), dim=0, keepdim=True)
                embeddings_list.append(F.normalize(mean_embedding)) 
                labels_list.append(class_idx)
                
        self.gallery.save_gallery(torch.cat(embeddings_list, dim=0), torch.tensor(labels_list, device=self.device))

    def predict_top_k(self, image_path: str, k: int = 3) -> List[Tuple[str, float]]:
        """Gelen resmi galeriyle karşılaştırıp K adet tahmin döner."""
        if self.gallery.embeddings is None:
            raise ValueError("Galeri yüklenmedi.")
            
        tensor = prepare_image_for_inference(image_path, self.device)
        if tensor is None: return []
        
        with torch.no_grad():
            query_embedding = F.normalize(self.model(tensor)) 
            similarities = torch.matmul(query_embedding, self.gallery.embeddings.T).squeeze(0)
            
            actual_k = min(k, len(self.gallery.labels))
            top_scores, top_indices = torch.topk(similarities, k=actual_k)
            
            results = []
            for i in range(actual_k):
                score = top_scores[i].item()
                predicted_label = self.gallery.labels[top_indices[i]].item()
                identity = self.gallery.class_mapping.get(predicted_label, "Unknown_ID")
                results.append((identity, score))
            return results

    def register_new_turtle(self, image_path: str, new_identity_name: str) -> bool:
        """Yeni resmi okur, parmak izini çıkarır ve Gallery sınıfına eklemesini söyler."""
        tensor = prepare_image_for_inference(image_path, self.device)
        if tensor is None: return False
        with torch.no_grad():
            new_embedding = F.normalize(self.model(tensor)) 
        
        self.gallery.add_record(new_embedding, new_identity_name)
        return True