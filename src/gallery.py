# src/gallery.py
import torch
import json
import os
from typing import Dict, Tuple

class TurtleGallery:
    """SADECE Veri yönetimi (CRUD İşlemleri) yapar. Modeli bilmez."""
    def __init__(self, mapping_path: str, gallery_path: str, device: str):
        self.mapping_path = mapping_path
        self.gallery_path = gallery_path
        self.device = device
        self.embeddings = None
        self.labels = None
        self.class_mapping: Dict[int, str] = {}
        
        self._load_mapping()
        self._load_gallery_if_exists()

    def _load_mapping(self):
        """JSON dosyasından ID'leri çeker."""
        if os.path.exists(self.mapping_path):
            with open(self.mapping_path, 'r', encoding='utf-8') as f:
                self.class_mapping = {int(k): v for k, v in json.load(f).items()}

    def _save_mapping(self):
        """JSON dosyasına yeni ID'leri yazar."""
        with open(self.mapping_path, 'w', encoding='utf-8') as f:
            json.dump({str(k): v for k, v in self.class_mapping.items()}, f, indent=4)

    def _load_gallery_if_exists(self):
        """PT dosyasından tensörleri çeker."""
        if os.path.exists(self.gallery_path):
            data = torch.load(self.gallery_path, map_location=self.device)
            self.embeddings = data['embeddings']
            self.labels = data['labels']

    def save_gallery(self, embeddings: torch.Tensor, labels: torch.Tensor):
        """Tensörleri diske kaydeder."""
        self.embeddings = embeddings
        self.labels = labels
        torch.save({'embeddings': self.embeddings, 'labels': self.labels}, self.gallery_path)

    def add_record(self, new_embedding: torch.Tensor, new_identity_name: str):
        """Yeni bir kimliği sisteme ekler."""
        if self.embeddings is None:
            raise ValueError("Galeri boş, önce galeri oluşturulmalı.")
            
        new_label_idx = max(self.class_mapping.keys(), default=-1) + 1
        self.class_mapping[new_label_idx] = new_identity_name
        self._save_mapping()

        self.embeddings = torch.cat([self.embeddings, new_embedding], dim=0)
        self.labels = torch.cat([self.labels, torch.tensor([new_label_idx], device=self.device)], dim=0)
        self.save_gallery(self.embeddings, self.labels)

    def delete_record(self, identity_name: str) -> bool:
        """İstenilen kimliği JSON ve PT'den maskeleyerek siler."""
        target_key = next((k for k, v in self.class_mapping.items() if v == identity_name), None)
        if target_key is None or self.embeddings is None:
            return False
        
        del self.class_mapping[target_key]
        self._save_mapping()

        mask = (self.labels != target_key)
        self.embeddings = self.embeddings[mask]
        self.labels = self.labels[mask]
        self.save_gallery(self.embeddings, self.labels)
        return True