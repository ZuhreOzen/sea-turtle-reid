# tests/test_model.py
import pytest
import torch
from src.model import SeaTurtleModel
from src.loss import ArcFaceLoss

def test_seaturtlemodel_output_shape():
    # Arrange: Modeli 512 embedding boyutu ile başlat
    model = SeaTurtleModel(embedding_size=512)
    batch_size = 2
    # Act: [batch_size, channels, height, width] formatında sahte tensör oluştur
    dummy_input = torch.randn(batch_size, 3, 300, 300)
    output = model(dummy_input)
    
    # Assert: Çıktının boyutunu kontrol et
    assert output.shape == (batch_size, 512), f"Hata: Beklenen tensör boyutu (2, 512), ancak {output.shape} elde edildi."

def test_arcfaceloss_valid_output():
    num_classes = 10
    loss_fn = ArcFaceLoss(num_classes=num_classes, embedding_size=512)
    
    batch_size = 2
    dummy_embeddings = torch.randn(batch_size, 512)
    dummy_labels = torch.tensor([3, 7])
    
    # Düzeltme: Loss modülü artık Tuple dönüyor, atama işlemi güncellendi
    loss, output = loss_fn(dummy_embeddings, dummy_labels)
    
    assert isinstance(loss.item(), float), "Hata: Kayıp değeri bir skaler (float) dönmedi."
    assert not torch.isnan(loss), "Hata: Kayıp değeri NaN (Not a Number) olarak hesaplandı."


def test_seaturtlemodel_insightface_neck():
    # Arrange: Modeli yeni boyun mimarisiyle başlat
    model = SeaTurtleModel(embedding_size=512)
    model.train() # Dropout ve BatchNorm'un aktif olduğu senaryoyu test et
    batch_size = 2
    
    # Act: [batch_size, channels, height, width] formatında rastgele tensör
    dummy_input = torch.randn(batch_size, 3, 300, 300)
    output = model(dummy_input)
    
    # Assert: Boyut ve veri bütünlüğü kontrolleri
    assert output.shape == (batch_size, 512), f"Kritik Hata: Beklenen boyut (2, 512), {output.shape} alındı."
    assert not torch.isnan(output).any(), "Hata: BatchNorm1d sonrası tensörde NaN değerler oluştu!"