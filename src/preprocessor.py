import torchvision.transforms as T
from src.interfaces import IPreprocessor

class TurtlePreprocessor(IPreprocessor):
    def __init__(self, is_train=True):
        if is_train:
            self.transform = T.Compose([
                T.Resize((300, 300)),
                T.RandomHorizontalFlip(p=0.2),
                T.RandomRotation(degrees=15), # EKLENDİ: Model farklı kamera açılarını da öğrensin
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1), # Su altı yansıma ve ışık paraziti
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = T.Compose([
                T.Resize((300, 300)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __call__(self, image):
        return self.transform(image)