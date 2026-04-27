# QuantumGene - Kuantum Gen Terapisi Simülasyon Platformu

🧬 **QuantumGene**, genetik hastalıkların CRISPR tabanlı tedavisini simüle etmek için kuantum-ilhamlı bir yapay zeka platformudur. Bu araç, gen düzenleme süreçlerinin potansiyel sonuçlarını ve başarı oranlarını, kuantum süperpozisyon ve dolanıklık prensiplerini modelleyerek tahmin eder.

![Platform Arayüzü](https://raw.githubusercontent.com/omeredebal/quantum-gene-therapy/main/screenshot.png)

---

## 🚀 Temel Özellikler

- **🧬 Kuantum Motoru:** CRISPR mutasyonlarını tahmin etmek için kuantum süperpozisyonunu simüle eden bir sinir ağı motoru.
- **🔬 Hastalık Profilleri:** `BRCA1`, `CFTR (Kistik Fibrozis)`, `HTT (Huntington)` gibi yaygın genetik hastalıklar için önceden tanımlanmış profiller.
- **🖥️ Web Arayüzü:** Simülasyonları çalıştırmak, parametreleri ayarlamak ve sonuçları görselleştirmek için modern ve reaktif bir web arayüzü.
- **🐍 Python Backend:** Flask ile oluşturulmuş, simülasyonları yöneten ve sonuçları sunan güçlü bir API.
- **📊 Detaylı Sonuçlar:** Başarı oranı, istenmeyen mutasyon riski, protein sentezi analizi ve kuantum durumu gibi ayrıntılı simülasyon çıktıları.

## 🛠️ Teknolojiler

- **Backend:**
  - Python 3
  - Flask & Flask-CORS
  - NumPy
- **Frontend:**
  - HTML5
  - CSS3 (Modern Tasarım)
  - JavaScript (Vanilla)
- **Çalıştırma:**
  - Bash Script (`start.sh`)
  - Python HTTP Sunucusu

## 🏁 Projeyi Çalıştırma

Projeyi yerel makinenizde başlatmak için aşağıdaki adımları izleyin:

1. **Depoyu klonlayın (veya indirin):**

   ```bash
   git clone https://github.com/omeredebal/quantum-gene-therapy.git
   cd quantum-gene-therapy
   ```

2. **Başlatma script'ini çalıştırın:**
   Bu script, gerekli Python paketlerini kuracak, backend API'ını ve frontend sunucusunu otomatik olarak başlatacaktır.

   ```bash
   ./start.sh
   ```

3. **Tarayıcıda açın:**
   Platforma erişmek için tarayıcınızda [http://localhost:3000](http://localhost:3000) adresini ziyaret edin.
   - **Backend API:** `http://localhost:5050`
   - **Frontend Arayüzü:** `http://localhost:3000`

## 📂 Proje Yapısı

```
.
├── README.md               # Bu döküman
├── start.sh                # Projeyi başlatan script
├── backend/
│   ├── quantum_engine.py   # Kuantum simülasyon motoru
│   ├── server.py           # Flask API sunucusu
│   └── requirements.txt    # Gerekli Python paketleri
└── frontend/
    └── index.html          # Web arayüzü
```

## 🤝 Katkıda Bulunma

Bu proje, genetik ve kuantum bilişim alanında bir keşif aracıdır. Katkılarınız, platformu daha güçlü ve gerçekçi hale getirebilir. Pull request'ler ve issue'lar açmaktan çekinmeyin!
