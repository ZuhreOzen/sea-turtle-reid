# 🐢 Sea Turtle Re-ID: Birey Tanıma ve Takip Sistemi

Bu proje, deniz kaplumbağalarının yüz desenlerindeki eşsiz biyometrik özellikleri (parmak izi) kullanarak **Birey Tanıma (Individual Identification - Re-ID)** işlemi yapan derin öğrenme tabanlı bir yapay zeka sistemidir.

Proje, standart sınıflandırma (classification) problemlerinin ötesine geçerek **Metric Learning (Metrik Öğrenme)** ve **Open-Set Recognition (Açık Küme Tanıma)** mimarileriyle inşa edilmiştir.

## ✨ Öne Çıkan Özellikler (Sistem Yetenekleri)

*   **Derin Metrik Öğrenme:** EfficientNetV2 omurgası ve ArcFace (Additive Angular Margin Loss) boyun mimarisi kullanılarak, her kaplumbağa için 512 boyutlu eşsiz bir uzaysal vektör (embedding) çıkartılır.
*   **Dinamik Galeri Sistemi:** Sistemi baştan eğitmeye gerek kalmadan (`gallery.pt`), sadece tek bir fotoğraf üzerinden yeni bir kaplumbağa sisteme saniyeler içinde kaydedilebilir (Zero-Shot benzeri kayıt).
*   **Bilinmeyen Tespiti (Unknown Detection):** Sistem, belirlediğimiz Kosinüs Benzerlik Eşiği'nin (Threshold) altında kalan canlıları veya objeleri tespit ederek "Kayıtsız Birey (Unknown)" uyarısı verir. Veri zehirlenmesini önler.
*   **Modern Web Arayüzü:** Streamlit ile geliştirilmiş kullanıcı dostu arayüz. Yüklenen fotoğraflar diske kaydedilmeden RAM üzerinde işlenir (I/O Optimizasyonu) ve sistem önbelleğe (Caching) alınarak RAM şişmeleri (Memory Leak) engellenir.

## 🛠️ Kullanılan Teknolojiler

*   **Python 3.x**
*   **PyTorch & Torchvision:** Model eğitimi ve tensör işlemleri.
*   **EfficientNetV2-S:** Yüksek performanslı özellik çıkarıcı omurga (Feature Extractor).
*   **Streamlit:** Web arayüzü ve UX tasarımı.
*   **Scikit-Learn:** Metrik ölçümleri (Accuracy, Precision, Recall).

## 📊 Veri Seti (Dataset)

Bu projede, modelin eğitimi ve test edilmesi için WildlifeDatasets tarafından sağlanan ve Kaggle üzerinde açık kaynaklı olarak sunulan **SeaTurtleIDHeads** veri seti kullanılmıştır. 

*   **Kaynak:** [Kaggle - SeaTurtleIDHeads Dataset](https://www.kaggle.com/datasets/wildlifedatasets/seaturtleidheads)
*   **İçerik:** Veri seti, farklı açılardan ve aydınlatma koşullarından çekilmiş deniz kaplumbağası (baş/yüz bölgesi) fotoğraflarını içermektedir.
*   **Entegrasyon:** Projeyi kendi bilgisayarınızda çalıştırmak için bu veri setini indirip, arşivden çıkan dosyaları proje ana dizininde `turtles-data(heads)/` adlı bir klasöre yerleştirmeniz gerekmektedir.

## 🚀 Kurulum ve Çalıştırma

### 1. Projeyi Klonlayın

git clone [https://github.com/ZuhreOzen/sea-turtle-reid.git](https://github.com/ZuhreOzen/sea-turtle-reid.git)
```bash
cd sea-turtle-reid
```
### 2. Gerekli Kütüphaneleri Yükleyin
Sanal ortam (virtual environment) oluşturmanız tavsiye edilir:
```bash
pip install -r requirements.txt
```
### 3. Veri Setini Hazırlama
Elinizdeki ham veri setini izole etmek ve eğitim/sunum kasalarına ayırmak için
```bash
python scripts/prepare_dataset.py
```

### 4. Canlı Sistemi (Web Arayüzü) Başlatma
Model ağırlıkları hazırsa, tarayıcı üzerinden sistemi test etmek için
```bash
streamlit run app.py
```
