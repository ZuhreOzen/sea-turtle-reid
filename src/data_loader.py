# src/data_loader.py
import os
from PIL import Image
from src.interfaces import ISeaTurtleDataset
from src.preprocessor import TurtlePreprocessor

class SeaTurtleDataset(ISeaTurtleDataset):
    # DİKKAT: Sabit yol (C:\Users\...) silindi. Kullanıcı yolu vermek zorunda.
    def __init__(self, root_dir: str, preprocessor: TurtlePreprocessor = None):
        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"Veri seti klasörü bulunamadı: {root_dir}")
            
        self.root_dir = root_dir
        self.preprocessor = preprocessor
        self.image_paths = []
        self.labels = []
        
        classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

        for cls_name in classes:
            cls_dir = os.path.join(root_dir, cls_name)
            for img_name in os.listdir(cls_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(cls_dir, img_name))
                    self.labels.append(self.class_to_idx[cls_name])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]

        if self.preprocessor:
            image = self.preprocessor(image)

        return image, label