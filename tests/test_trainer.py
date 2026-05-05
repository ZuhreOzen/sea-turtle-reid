import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.trainer import SeaTurtleTrainer


# NEDEN init EKLEDİK TEKRAR ARAŞTIR
# İzole test için sahte model (Mock)
class MockModel(nn.Module):
    def __init__(self):
        super().__init__()
        # PyTorch'un ağırlık güncellemesini test edebilmesi için bir parametre ekliyoruz
        self.param = nn.Parameter(torch.ones(1)) 

    def forward(self, x):
        # [batch_size, 512] boyutunda sahte bir embedding döndürür
        return torch.randn(x.size(0), 512) 

# İzole test için güncellenmiş sahte loss (Mock)
class MockLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # ArcFace içindeki ağırlıkları simüle etmek için
        self.weight = nn.Parameter(torch.ones(10, 512)) 

    def forward(self, embeddings, labels):
        # Yeni mimari: Hem Loss (skaler) hem de Logits (tahmin matrisi) döndürür
        loss = torch.tensor(2.5, requires_grad=True)
        logits = torch.randn(embeddings.size(0), 10) # 10 kaplumbağa ID'si varmış gibi
        return loss, logits

def test_trainer_execution():
    # 1. Arrange: Sahte veri seti ve ortamın hazırlanması
    x = torch.randn(8, 3, 300, 300) # 8 resim
    y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]) # 4 farklı sınıf
    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=4)
    
    model = MockModel()
    loss_fn = MockLoss()
    optimizer = torch.optim.Adam(list(model.parameters()) + list(loss_fn.parameters()), lr=0.01)
    
    trainer = SeaTurtleTrainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        scheduler=None,
        device="cpu" # Testler genellikle CPU'da koşulur
    )
    
    # 2. Act: Eğitim ve Doğrulama döngülerinin çalıştırılması
    train_loss = trainer.train_epoch()
    val_loss = trainer.validate_epoch(epoch=1) # Artık epoch parametresi alıyor
    
    # 3. Assert: Sonuçların doğrulanması
    assert isinstance(train_loss, float), "Eğitim kaybı float türünde dönmedi."
    assert isinstance(val_loss, float), "Doğrulama kaybı float türünde dönmedi."
    assert train_loss > 0, "Kayıp değeri sıfırdan büyük olmalıdır."
    print("\n[TEST BAŞARILI] Trainer metrikleri ve döngü yapısı sorunsuz çalışıyor.")