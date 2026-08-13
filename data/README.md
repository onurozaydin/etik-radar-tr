# Veri kümesi notu

`seed_dataset.csv`, `etik_radar.dataset` modülü tarafından sabit bir rastgelelik tohumu ile üretilir.

Kaynak cümleler gerçek kişilere ait değildir. Telefon, e-posta ve bağlantılar güvenli örnek alan adları veya açıkça sahte değerler kullanır. Her satırda:

- `text`: Türkçe örnek içerik
- `labels`: `|` ile ayrılmış risk etiketleri
- `group_id`: aynı temel cümlenin varyasyonlarını birlikte tutan grup
- `source`: `synthetic_curated_v1`

Bu veri yalnızca eğitim ve portföy demosu içindir.

