import os
import shutil
import random
from pathlib import Path

def prepare_heads_dataset():
    # 1. PATH TANIMLAMALARI
    project_root = Path(__file__).parent.parent if "scripts" in str(Path(__file__)) else Path(__file__).parent
    
    # Ham verinin durduğu yer (Senin indirdiğin orijinal klasör)
    # Adresi senin klasör ismine göre güncelledim: images klasörünün bir üstü
    raw_heads_dir = project_root / "turtles-data(heads)" / "images"
    
    # Modelin okuyacağı tertemiz klasör
    train_dir = project_root / "cropped_heads"
    
    # Sunum kasaları
    presentation_cropped = project_root / "presentation_set_cropped"

    # 2. TEMİZLİK (Her çalıştığında sıfırdan, hatasız kurulum yapar)
    for folder in [train_dir, presentation_cropped]:
        if folder.exists():
            print(f"Eski {folder.name} temizleniyor...")
            shutil.rmtree(folder)
        folder.mkdir(parents=True)

    print("\n--- Veri Boru Hattı Başlatıldı ---")
    
    scanned_count = 0
    total_moved_to_train = 0
    total_moved_to_pres = 0

    # 3. OTOMATİK KOPYALAMA VE İZOLASYON
    # turtles-data(heads)/images içindeki t001, t002 klasörlerini gez
    for turtle_folder in raw_heads_dir.iterdir():
        if turtle_folder.is_dir():
            scanned_count += 1
            
            # Klasördeki resimleri bul
            images = [f for f in turtle_folder.iterdir() if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']]
            random.shuffle(images) # Karıştır ki her seferinde farklı resimler kasaya gitsin
            
            num_images = len(images)
            
            # İzolasyon (Presentation) için kaç tane ayrılacak?
            take_count = 0
            if num_images >= 100: take_count = 6
            elif num_images >= 50: take_count = 3
            elif num_images >= 13: take_count = 1
            
            # Klasörleri oluştur
            (train_dir / turtle_folder.name).mkdir(exist_ok=True)
            (presentation_cropped / turtle_folder.name).mkdir(exist_ok=True)
            
            # Resimleri dağıt
            for i, img_path in enumerate(images):
                if i < take_count:
                    # Sunum kasasına KOPYALA
                    shutil.copy(str(img_path), str(presentation_cropped / turtle_folder.name / img_path.name))
                    total_moved_to_pres += 1
                else:
                    # Eğitim klasörüne KOPYALA (Orijinal veri Turtles-data klasöründe güvende kalır)
                    shutil.copy(str(img_path), str(train_dir / turtle_folder.name / img_path.name))
                    total_moved_to_train += 1

    print(f"\nİşlem Tamamlandı!")
    print(f"Toplam Kimlik (Klasör): {scanned_count}")
    print(f"Eğitim Setine (cropped_heads) kopyalanan: {total_moved_to_train}")
    print(f"Sunum Setine (presentation_set) kopyalanan: {total_moved_to_pres}")
    print(f"\nArtık 'train.py' dosyasını güvenle çalıştırabilirsin.")

if __name__ == "__main__":
    prepare_heads_dataset()