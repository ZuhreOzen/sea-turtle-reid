# src/interfaces.py
from abc import ABC, abstractmethod
from torch.utils.data import Dataset
import torch.nn as nn
import torch

class IPreprocessor(ABC):
    @abstractmethod
    def __call__(self, image):
        pass

class ISeaTurtleDataset(Dataset, ABC):
    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def __getitem__(self, idx):
        pass

class IFeatureExtractor(nn.Module, ABC):
    @abstractmethod
    def forward(self, x):
        pass

class ITrainer(ABC):
    @abstractmethod    
    def train_epoch(self):
        pass

    @abstractmethod
    def validate_epoch(self, epoch=None):
        pass

# --- YENİ MİMARİYE UYGUN ARAYÜZLER ---
class IGallery(ABC):
    """Veri ve JSON yönetimini yapacak sınıfların soyut arayüzü (SRP)"""
    @abstractmethod
    def save_gallery(self, embeddings: torch.Tensor, labels: torch.Tensor) -> None:
        pass
        
    @abstractmethod
    def add_record(self, new_embedding: torch.Tensor, new_identity_name: str) -> None:
        pass

    @abstractmethod
    def delete_record(self, identity_name: str) -> bool:
        pass

class IPredictor(ABC):
    """Sadece tahmin işlemlerini yapacak sınıfların soyut arayüzü"""
    @abstractmethod
    def build_gallery_from_dataset(self, data_dir: str) -> None:
        pass

    @abstractmethod
    def predict_top_k(self, image_path: str, k: int) -> list:
        pass
    
    @abstractmethod
    def register_new_turtle(self, image_path: str, new_identity_name: str) -> bool:
        pass