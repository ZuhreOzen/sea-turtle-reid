# src/trainer.py
import torch
import torch.nn.functional as F
import os
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from src.interfaces import ITrainer

class SeaTurtleTrainer(ITrainer):
    # Parametreler (accumulation_steps, checkpoint_dir) içeri alındı (Clean Code)
    def __init__(self, model, train_loader, val_loader, optimizer, loss_fn, scheduler, 
                 device="cuda", accumulation_steps=8, checkpoint_dir="checkpoints"):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn.to(device)
        self.scheduler = scheduler
        self.device = device
        self.accumulation_steps = accumulation_steps
        self.checkpoint_dir = checkpoint_dir
        self.best_val_loss = float('inf')
        
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def _calculate_metrics(self, all_preds, all_labels):
        acc = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)
        return acc, precision, recall

    def train_epoch(self):
        self.model.train()
        total_loss, all_preds, all_labels = 0.0, [], []
        self.optimizer.zero_grad()
        
        pbar = tqdm(self.train_loader, desc="Eğitim")
        for i, (images, labels) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)
            embeddings = self.model(images)
            loss, logits = self.loss_fn(embeddings, labels)
            
            loss = loss / self.accumulation_steps 
            loss.backward()
            
            if (i + 1) % self.accumulation_steps == 0 or (i + 1) == len(self.train_loader):
                self.optimizer.step()
                self.optimizer.zero_grad()
            
            total_loss += (loss.item() * self.accumulation_steps)
            all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            pbar.set_postfix(loss=(loss.item() * self.accumulation_steps))

        avg_loss = total_loss / len(self.train_loader)
        acc, prec, rec = self._calculate_metrics(all_preds, all_labels)
        print(f"\n[Eğitim Sonu] Loss: {avg_loss:.4f}, Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}")
        return avg_loss, acc 

    def validate_epoch(self, epoch=None):
        self.model.eval()
        total_loss, all_preds, all_labels = 0.0, [], []
        
        with torch.no_grad():
            gallery_centers = F.normalize(self.loss_fn.weight)

            for images, labels in tqdm(self.val_loader, desc="Doğrulama"):
                images, labels = images.to(self.device), labels.to(self.device)
                
                embeddings = self.model(images)
                loss, _ = self.loss_fn(embeddings, labels)
                total_loss += loss.item()
                
                normalized_embeddings = F.normalize(embeddings)
                cosine_similarities = torch.matmul(normalized_embeddings, gallery_centers.T)
                preds = torch.argmax(cosine_similarities, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(self.val_loader)
        acc, prec, rec = self._calculate_metrics(all_preds, all_labels)
        
        print(f"[Doğrulama Sonu] Loss: {avg_loss:.4f}, Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}")

        if avg_loss < self.best_val_loss:
            self.best_val_loss = avg_loss
            best_model_path = os.path.join(self.checkpoint_dir, "best_model.pth")
            torch.save(self.model.state_dict(), best_model_path)
            print("--> En iyi model kaydedildi!")

        if self.scheduler:
            self.scheduler.step()
            
        return avg_loss, acc

    def save_last_model(self, total_epochs: int):
        last_model_path = os.path.join(self.checkpoint_dir, "last_model.pth")
        torch.save(self.model.state_dict(), last_model_path)
        # HATA DÜZELTİLDİ: Artık 40 yerine gerçek epoch sayısını yazdırıyor
        print(f"--> Son model (Epoch {total_epochs}) kaydedildi.")