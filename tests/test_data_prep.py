# tests/test_data_prep.py
import pytest
import torch
from torch.utils.data import DataLoader
from PIL import Image
from src.preprocessor import TurtlePreprocessor
from src.data_loader import SeaTurtleDataset

@pytest.fixture
def mock_turtle_data(tmp_path):
    """Zühre'nin yerel C: dizin yapısını test ortamında simüle eder."""
    base_dir = tmp_path / "images"
    base_dir.mkdir()
    
    # İki farklı ID klasörü oluştur (t001, t002)
    (base_dir / "t001").mkdir()
    (base_dir / "t002").mkdir()
    
    # Rastgele boyutlarda sahte resimler oluştur
    Image.new('RGB', (800, 600)).save(base_dir / "t001" / "img1.jpg")
    Image.new('RGB', (450, 450)).save(base_dir / "t002" / "img2.jpg")
    
    return str(base_dir)

def test_dataloader_tensor_shape(mock_turtle_data):
    # Arrange: Bağımlılıkları arayüzler üzerinden bağla
    preprocessor = TurtlePreprocessor(is_train=True)
    dataset = SeaTurtleDataset(root_dir=mock_turtle_data, preprocessor=preprocessor)
    batch_size = 2
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Act: Bir batch veri çek
    images, labels = next(iter(dataloader))
    
    # Assert: Boyutları ve türleri doğrula
    assert isinstance(images, torch.Tensor), "Hata: Çıktı bir PyTorch Tensörü değil."
    assert images.shape == (batch_size, 3, 300, 300), f"Hata: Beklenen tensör boyutu [2, 3, 300, 300], ancak {images.shape} elde edildi."
    assert len(labels) == batch_size, "Hata: Etiket sayısı batch_size ile uyuşmuyor."