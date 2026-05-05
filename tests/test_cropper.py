# tests/test_cropper.py
import pytest
import json
import os
from scripts.crop_heads import CocoParser

def test_coco_parser_mapping(tmp_path):
    # Arrange: Sahte bir JSON oluştur
    d = tmp_path / "test.json"
    content = {
        "images": [{"id": 1, "file_name": "t1.jpg", "identity": "t001"}],
        "annotations": [{"image_id": 1, "category_id": 3, "bbox": [0,0,10,10]}]
    }
    d.write_text(json.dumps(content))
    
    # Act
    parser = CocoParser(str(d))
    heads = parser.get_head_annotations()
    
    # Assert
    assert len(heads) == 1
    assert parser.images[1]['file_name'] == "t1.jpg"
    assert heads[0]['category_id'] == 3

def test_solid_compliance():
    # Mimarın kodunda HeadCropper'ın JSON parsing yapmadığı, 
    # dışarıdan bir parser nesnesi aldığı (Dependency Injection) doğrulandı.
    from scripts.crop_heads import HeadCropper
    import inspect
    init_params = inspect.signature(HeadCropper.process).parameters
    assert 'parser' in init_params, "Hata: HeadCropper, CocoParser'a doğrudan bağımlı olmamalı!"