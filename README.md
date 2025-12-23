# Gerçek Zamanlı Yüz İfadesi Tanıma Sistemi

## Proje Hakkında

Bu proje, webcam görüntüsü üzerinden gerçek zamanlı olarak yüz ifadelerini tanıyabilen bir yapay zeka uygulamasıdır. Derin öğrenme modeli kullanarak insan yüzlerindeki duygusal ifadeleri yüksek doğrulukla sınıflandırır.

## Özellikler

### Duygu Sınıflandırması
Sistem toplamda 7 farklı duygu durumunu tespit edebilir:
- Öfke (Angry)
- İğrenme (Disgust)
- Korku (Fear)
- Mutluluk (Happy)
- Üzüntü (Sad)
- Şaşkınlık (Surprise)
- Nötr (Neutral)

### Teknik Özellikler
- Gerçek zamanlı video işleme
- Çoklu yüz tespiti ve analizi
- Multiprocessing mimarisi ile optimize edilmiş performans
- Güven skoru gösterimi ile tahmin doğruluğu

## Gereksinimler

### Donanım
- Çalışan bir webcam
- En az 4GB RAM önerilir
- CPU veya GPU (isteğe bağlı, performans için)

### Yazılım Bağımlılıkları
- Python 3.7 veya üzeri
- TensorFlow 2.x
- Keras
- OpenCV (cv2)
- NumPy

### Model Dosyası
- FER_model.h5: Eğitilmiş derin öğrenme modeli (48x48 gri tonlama görüntüler için)

## Çalışma Mantığı

### Mimari Yapı

Proje, stabilite ve performans için özel bir multiprocessing mimarisi kullanır. Bu mimari, TensorFlow ve OpenCV kütüphaneleri arasındaki potansiel çakışmaları önlemek üzere tasarlanmıştır.

#### Ana Süreç (Main Process)
Ana süreç, görüntü yakalama ve kullanıcı arayüzünden sorumludur:
- Webcam'den video akışını yakalar
- OpenCV'nin Haar Cascade algoritması ile yüzleri tespit eder
- Tespit edilen yüzleri 48x48 piksel gri tonlama görüntülere dönüştürür
- Her yüz görüntüsünü tahmin sürecine gönderir
- Tahmin sonuçlarını ekranda görselleştirir

#### Tahmin Süreci (Predictor Process)
Ayrı bir süreç olarak çalışan tahmin birimi:
- TensorFlow modelini yükler ve hazır tutar
- Gelen yüz görüntülerini normalize eder
- Derin öğrenme modelini kullanarak duygu tahmini yapar
- Her tahmin için duygu etiketi ve güven skorunu döndürür

### İşlem Akışı

1. **Başlangıç Aşaması**
   - Predictor süreci başlatılır ve model belleğe yüklenir
   - Webcam bağlantısı kurulur ve yüz tespit algoritması hazırlanır
   - Süreçler arası iletişim kanalları (Queue) oluşturulur

2. **Görüntü İşleme Döngüsü**
   - Her kare webcam'den okunur
   - Görüntü gri tonlamaya çevrilir (yüz tespiti için)
   - Haar Cascade algoritması ile karede yüzler tespit edilir
   - Her tespit edilen yüz için:
     - Yüz bölgesi kesilir ve 48x48 piksel boyutuna ölçeklenir
     - Tahmin sürecine gönderilir
     - Model tarafından işlenir ve duygu etiketi üretilir
     - Sonuç ana sürece geri döndürülür

3. **Görselleştirme**
   - Her yüzün etrafına renkli dikdörtgen çizilir
   - Tespit edilen duygu etiketi ve güven skoru yüzün üstüne yazılır
   - İşlenmiş görüntü ekranda gösterilir

4. **Sonlandırma**
   - Kullanıcı 'q' tuşuna basarak uygulamayı kapatabilir
   - Tüm kaynaklar düzgün şekilde temizlenir
   - Süreçler ve webcam bağlantısı kapatılır

## Model Detayları

### Model Mimarisi
Proje, önceden eğitilmiş bir Convolutional Neural Network (CNN) modeli kullanır. Model:
- 48x48 piksel gri tonlama görüntüler üzerinde çalışır
- Her duygu sınıfı için olasılık değerleri üretir
- Softmax aktivasyonu ile en yüksek olasılıklı duyguyu seçer

### Ön İşleme
- Görüntüler 0-1 aralığına normalize edilir (255'e bölünür)
- Gri tonlama formatında işlenir
- Model girişi için uygun tensor boyutlarına dönüştürülür

## Performans Optimizasyonları

### Multiprocessing Yaklaşımı
- TensorFlow işlemleri ayrı bir süreçte izole edilir
- OpenCV ile TensorFlow arasındaki bellek çakışmaları önlenir
- 'spawn' yöntemi kullanılarak temiz süreç belleği garanti edilir

### Senkron İşlem Modeli
- Her yüz için tahmin sıralı olarak yapılır
- Race condition durumları engellenir
- Sonuç tutarlılığı sağlanır

## Kullanım Senaryoları

- Duygusal tepki analizi ve araştırmaları
- İnsan-bilgisayar etkileşimi uygulamaları
- Eğitim ve öğrenme amaçlı demonstrasyonlar
- Müşteri deneyimi ve memnuniyet analizi
- Sağlık ve terapi uygulamaları için yardımcı araç

## Sınırlamalar ve Notlar

- Sistem, yüz ifadelerinin net olduğu, iyi aydınlatılmış ortamlarda en iyi performansı gösterir
- Aşırı yan açılar veya kısmi yüz görüntüleri tanıma doğruluğunu düşürebilir
- Webcam kalitesi sonuçları doğrudan etkiler
- Gerçek zamanlı işlem için stabil bir sistem kaynağı gerektirir
- Çoklu yüz tespitinde performans, yüz sayısına bağlı olarak değişebilir

## Lisans ve Sorumluluk Reddi

Bu proje, akademik ve eğitim amaçlı kullanım için geliştirilmiştir. Ticari kullanım öncesinde gerekli izinlerin alınması ve veri gizliliği düzenlemelerine uyulması önemlidir.
