# src/model.py
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
from src.interfaces import IFeatureExtractor

class SeaTurtleModel(IFeatureExtractor):
    def __init__(self, embedding_size=512):
        super(SeaTurtleModel, self).__init__()
        
        # efficientnet_v2_s modelini yüklüyoruz
        self.model = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.DEFAULT)

        # Classifier giriş feature sayısını al (V2-S için 1280)
        in_features = self.model.classifier[1].in_features

        # --- ALTIN DOKUNUŞ: ARCFACE BOYUN (NECK) MİMARİSİ ---
        self.model.classifier = nn.Sequential(
            # 1. ZIRH: %50 Unutma Oranı. Modelin ezberlemesini yasaklar, genellemeyi artırır.
            nn.Dropout(p=0.2), 
            
            # 2. DÖNÜŞÜM: 1280'i 512'ye düşürür. ArcFace açılarla çalıştığı için bias'ı kapatıyoruz.
            nn.Linear(in_features, embedding_size, bias=False),
            
            # 3. DENGELEYİCİ: 512 boyutlu vektörü ArcFace'e (Kosinüs uzayına) girmeden önce hizalar.
            nn.BatchNorm1d(embedding_size) 
        )

    # İki tane forward vardı, tek ve temiz haline getirdik.
    def forward(self, x):
        # [batch_size, 3, 300, 300] -> [batch_size, 512]
        return self.model(x)


