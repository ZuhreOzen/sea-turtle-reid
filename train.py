# train.py
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import json 
import csv  
from pathlib import Path

# src klasöründeki modüller
from src.preprocessor import TurtlePreprocessor
from src.data_loader import SeaTurtleDataset
from src.model import SeaTurtleModel
from src.loss import ArcFaceLoss
from src.trainer import SeaTurtleTrainer

def main():
    print("Veri boru hattı başlatılıyor...")
    
    # KESİNLİK (Clean Code): Dosya yolları C:\ ile başlamaz, projeye göre dinamik bulunur.
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "cropped_heads"
    mapping_path = project_root / "class_mapping.json"
    history_path = project_root / "history.csv"
    
    # Toplam epoch sayısını tek bir değişkene bağladık (Magic Number önlemi)
    TOTAL_EPOCHS = 45 
    
    preprocessor = TurtlePreprocessor(is_train=True)
    full_dataset = SeaTurtleDataset(root_dir=str(data_dir), preprocessor=preprocessor)
    
    idx_to_class = {str(v): k for k, v in full_dataset.class_to_idx.items()}
    with open(mapping_path, "w", encoding='utf-8') as f:
        json.dump(idx_to_class, f, indent=4)
    print("--> Web arayüzü için 'class_mapping.json' başarıyla kaydedildi!")

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, drop_last=False)
    
    print(f"Toplam Veri: {len(full_dataset)} | Eğitim: {train_size} | Doğrulama: {val_size}")
    
    num_classes = len(full_dataset.class_to_idx)
    
    model = SeaTurtleModel(embedding_size=512)
    loss_fn = ArcFaceLoss(num_classes=num_classes, embedding_size=512)
    optimizer = optim.AdamW(list(model.parameters()) + list(loss_fn.parameters()), lr=1e-4)
    
    # HATA DÜZELTİLDİ: T_max artık TOTAL_EPOCHS (45) ile senkronize çalışıyor.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS)
    
    trainer = SeaTurtleTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        scheduler=scheduler,
        accumulation_steps=8, # Parametre dışarıdan veriliyor
        checkpoint_dir=str(project_root / "checkpoints") # Dinamik yol
    )
    
    history_file = open(history_path, mode="w", newline="")
    csv_writer = csv.writer(history_file)
    csv_writer.writerow(["Epoch", "Train_Loss", "Train_Acc", "Val_Loss", "Val_Acc", "Learning_Rate"])
    
    print(f"{TOTAL_EPOCHS} Epoch'luk Final Eğitimi Başlıyor...")
    
    for epoch in range(1, TOTAL_EPOCHS + 1): 
        train_loss, train_acc = trainer.train_epoch()
        val_loss, val_acc = trainer.validate_epoch(epoch)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch}/{TOTAL_EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {current_lr:.7f}")
        
        csv_writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc, current_lr])
        history_file.flush() 
    
    history_file.close()
    trainer.save_last_model(total_epochs=TOTAL_EPOCHS) # Artık dinamik ve doğru mesaj veriyor

if __name__ == "__main__":
    main()