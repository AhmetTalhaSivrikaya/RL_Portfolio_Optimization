# 📈 Pekiştirmeli Öğrenme (RL) Tabanlı Dinamik Portföy Optimizasyonu

Borsa İstanbul (BIST) hisse senetlerinin tarihsel fiyat hareketlerini, teknik indikatörlerini ve piyasa endeksi (`XU100`) dinamiklerini analiz ederek sermaye dağılımını dinamik olarak optimize eden **Derin Pekiştirmeli Öğrenme (Proximal Policy Optimization - PPO)** tabanlı portföy yönetim sistemi.

Proje; **özel Gymnasium borsa simülasyon ortamı**, **çoklu seed ile eğitilmiş PPO ajanları ve Policy Ensemble mekanizması**, **klasik finansal referans modelleri (Markowitz Ortalama-Varyans Optimizasyonu ve Buy & Hold)** ile **etkileşimli Streamlit performans analizi panelinden** oluşur.

---

## 🎯 Temel Özellikler ve Metodoloji

* **Varlık Evreni ve Piyasa Bağlamı:** BIST30'un farklı sektörlerini temsil eden 5 hisse senedi (`THYAO.IS`, `GARAN.IS`, `ASELS.IS`, `KCHOL.IS`, `BIMAS.IS`), nakit pozisyonu (`W_CASH`) ve piyasa rejimi göstergesi (`MKT_xu100`) üzerinde çalışır.
* **Sızıntısız (Leak-Free) Kronolojik Veri Ayrımı:** Zaman serisi bütünlüğünü korumak için rastgele bölme yerine kronolojik ayrım uygulanır (`2018–2023` Eğitim, `2023–2024` Doğrulama, `2024–2025` Out-of-Sample Test). Özellik ölçeklendirme (`StandardScaler`) yalnızca eğitim setine fit edilir.
* **Gerçekçi İşlem Maliyeti ve Rebalans Kısıtları:** Hem RL ortamında hem de referans modellerde tek yönlü turnover üzerinden **%0.1 (binde 1)** komisyon uygulanır. Ajan, gereksiz işlem maliyetini önlemek amacıyla haftalık yeniden dengeleme (`rebalance_freq = 5` işlem günü) ve minimum değişim eşiği (`rebalance_threshold = 0.05`) ile çalışır.
* **Marjinal Drawdown Korumalı Ödül Fonksiyonu:** Logaritmik net portföy getirisine ek olarak turnover maliyeti ve kritik eşik (`%15`) üzerindeki günlük marjinal düşüş artışlarını cezalandıran risk-duyarlı ödül yapısı kullanılır.
* **Çoklu Seed Eğitim ve Policy Ensemble:** Rastgele başlangıç etkisini azaltmak için modeller 3 farklı seed (`42, 43, 44`) ile eğitilir; en yüksek validation Sharpe oranına sahip tekil model (`best_seed = 43`) ile 3 seed'in Softmax ağırlık ortalamasını alan **RL Ensemble** stratejisi birlikte değerlendirilir.

---

## 📊 Out-of-Sample Test Dönemi Performans Karşılaştırması (`2024-11-13` → `2025-12-31`)

286 işlem günü boyunca başlangıç sermayesi **100.000 TL**, komisyon oranı **%0.1** ve yıllık risksiz getiri oranı **%0** kabul edilerek elde edilen test sonuçları:

| Metrik | Buy & Hold (Eşit Ağırlık) | Markowitz (Max Sharpe) | Tekil PPO Ajanı (Seed 43) | **PPO Ensemble (42+43+44)** |
| :--- | :---: | :---: | :---: | :---: |
| **Son Portföy Değeri** | 159.760 TL | 108.298 TL | 127.296 TL | **154.773 TL** |
| **Toplam Net Getiri** | %59.76 | %8.30 | %27.30 | **%54.77** |
| **Yıllıklandırılmış Getiri** | %51.11 | %7.28 | %23.70 | **%46.94** |
| **Sharpe Oranı** | 1.689 | 0.387 | 1.019 | **1.821** |
| **Max Drawdown** | -%16.27 | -%19.67 | -%12.73 | **-%12.42** |
| **Ortalama Günlük Turnover** | 0.000 | — | 0.152 | **0.095** |
| **Toplam Ödenen Komisyon** | Tek seferlik alım | Günlük rebalans | 4.912 TL | **3.643 TL** |

### Öne Çıkan Bulgular
* **Üstün Riske Göre Düzeltilmiş Getiri:** **RL Ensemble** modeli, 3 farklı seed'in politika dağılımlarını birleştirerek bireysel tahmin gürültüsünü sönümlemiş; **1.821 Sharpe oranı** ve **-%12.42 Max Drawdown** ile hem klasik Markowitz modelini (**0.387 Sharpe**) hem de Buy & Hold stratejisini (**1.689 Sharpe / -%16.27 Max DD**) risk-getiri verimliliğinde geride bırakmıştır.
* **Klasik Optimizasyona Karşı Dayanıklılık:** Geçmiş kovaryans matrisine aşırı uyum sağlayarak yalnızca %8.30 getiri üretebilen Markowitz modeline kıyasla RL Ensemble **6.6 kat** daha yüksek net getiri sağlamıştır.
* **Dinamik Rejim ve Nakit Yönetimi:** Marjinal drawdown koruması sayesinde ajan düşüş dönemlerinde nakit (`W_CASH`) ağırlığını yükselterek portföy kaybını sınırlandırmış, yükseliş trendlerinde ise momentumu güçlü BIST30 hisselerine dinamik sermaye kaydırmıştır.

---

## 🛠️ Kurulum ve Çalıştırma

### 1. Kurulum
```bash
git clone [https://github.com/AhmetTalhaSivrikaya/RL_Portfolio_Optimization.git](https://github.com/AhmetTalhaSivrikaya/RL_Portfolio_Optimization.git)
cd RL_Portfolio_Optimization

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS / WSL:
source venv/bin/activate

python -m pip install -r requirements.txt
```

### 2. Uçtan Uca Pipeline
```bash
# 1. Veri setini indir ve teknik indikatörleri üret
python -m src.data_loader.pipeline

# 2. PPO ajanını çoklu seed (42, 43, 44) ile eğit ve en iyi modeli seç
python src/rl_agent/train.py --seeds 42 43 44 --timesteps 200000

# 3. En iyi tekil RL modelini ve çoklu seed ensemble modelini test setinde değerlendir
python src/rl_agent/evaluate.py --split test
python src/rl_agent/evaluate.py --split test --ensemble

# 4. Markowitz ve Buy & Hold baseline sonuçlarını üret
python -m src.baseline.portfolio_baselines

# 5. Tüm çıktı dosyalarının veri sözleşmesi ve ağırlık tutarlılığını doğrula
python src/rl_agent/market_data_validator.py
```

### 3. Etkileşimli Performans Paneli ve Testler
```bash
# Streamlit analiz panelini başlat
python -m streamlit run src/metrics_ui/app.py

# Birim ve sözleşme testlerini çalıştır
pytest -v
```