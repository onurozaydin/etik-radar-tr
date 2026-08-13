# EtikRadar TR

EtikRadar TR, Türkçe dijital içerikleri beş sorumlu yapay zekâ risk alanında çok etiketli olarak sınıflandıran ve kişisel verileri maskeleyen uçtan uca bir NLP projesidir.

## Risk etiketleri

- `privacy`: kişisel veri ve mahremiyet riski
- `misinformation`: doğrulanmamış veya yanıltıcı iddia
- `cybersecurity`: kimlik avı, parola/hesap veya zararlı bağlantı riski
- `manipulation`: baskı, sahte kıtlık, korku veya duygusal yönlendirme
- `harmful_content`: tehdit, hakaret veya zarar teşviki

## Neden özgün?

- Onur İbrahim Özaydın'ın dijital vatandaşlık, etik, mahremiyet ve sorumluluk çalışma alanını çalışan bir ML sistemine dönüştürür.
- Kelime ve karakter n-gramlarını birleştiren çok etiketli bir model kullanır.
- Eğitim/test ayrımını temel cümle grupları üzerinden yapar; aynı cümlenin varyasyonları iki tarafa dağıtılmaz.
- Model tahmini ile deterministik PII tespitini birlikte sunar.
- Tahmin edilen her risk için etkili n-gramları açıklama olarak döndürür.

> Veri kümesi sentetik ve elle seçilmiş başlangıç cümlelerinden üretilmiştir. Model eğitim/portföy demosudur; gerçek dünyada moderasyon veya hukuki karar vermek için kullanılmamalıdır.

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Veri üretimi ve eğitim

```bash
python -m etik_radar.train --output artifacts
```

Komut, `artifacts/model.joblib` ve `artifacts/metrics.json` dosyalarını oluşturur.
Karar eşiği yalnızca validation grubunda seçilir; test grubu son ölçüm için ayrı tutulur.

## Analiz

```bash
python -m etik_radar.cli --model artifacts/model.joblib --text "Hesabın kapanacak, hemen bu bağlantıya gir: http://ornek.test"
```

## API

```bash
uvicorn etik_radar.api:app --reload
```

API model yolunu `ETIK_RADAR_MODEL` ortam değişkeninden alır. Varsayılan: `artifacts/model.joblib`.

`POST /analyze`

```json
{
  "text": "Şifreni doğrulamak için hemen bağlantıya tıkla."
}
```

## Test

```bash
python -m unittest discover -s tests -v
```

## Sınırlılıklar

- Başlangıç veri kümesi production kullanımı için yeterli değildir.
- Risk skorları olasılık kalibrasyonu yapılmadan karar eşiği olarak kullanılmamalıdır.
- İroni, bağlam ve yeni saldırı biçimleri için insan incelemesi gerekir.
