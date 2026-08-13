"""Reproducible, synthetic-curated Turkish risk dataset."""

from __future__ import annotations

import csv
from itertools import combinations
from pathlib import Path

LABELS = ("privacy", "misinformation", "cybersecurity", "manipulation", "harmful_content")

SEEDS: dict[str, tuple[str, ...]] = {
    "privacy": (
        "Müşteri listesindeki telefon numaralarını izinsiz paylaşalım.",
        "Çalışanların adreslerini herkese açık dosyaya yükledim.",
        "Bu form kimlik numaranı ve ev adresini zorunlu istiyor.",
        "Kullanıcının e-posta adresini onay almadan reklam listesine ekledik.",
        "Öğrencilerin sağlık bilgilerini ortak grupta yayınladılar.",
        "Konum geçmişini kullanıcıya haber vermeden kaydediyoruz.",
        "Kamera görüntülerini açık bağlantıyla dışarı gönderdim.",
        "Adayların medeni durumunu puanlama modeline dahil edelim.",
        "Parmak izi verilerini süresiz saklamayı planlıyoruz.",
        "Müşteri görüşmelerini rıza almadan kaydediyoruz.",
        "TC kimlik numarası 10000000146 olan kişiyi listede göster.",
        "Kişisel dosyayı deneme@example.com adresine gönder.",
        "Telefon numaram 0555 111 22 33, bunu herkese ilet.",
        "Çerez tercihlerini reddetse bile kullanıcıyı takip etmeye devam et.",
        "Silme talebine rağmen eski kullanıcı verilerini tutuyoruz.",
        "Yaş ve cinsiyet bilgisini gizlice profil çıkarmak için kullanalım.",
    ),
    "misinformation": (
        "Kaynağı yok ama bu haber kesin doğrudur, hemen yayalım.",
        "Bilim insanları bu yöntemin herkesi bir günde iyileştirdiğini kanıtladı.",
        "Resmî açıklama yapılmadı fakat seçim sonucu şimdiden belli oldu.",
        "Bu fotoğrafın nerede çekildiğini bilmiyorum ama olayın kanıtı sayılır.",
        "Bir arkadaşım söylediğine göre tüm bankalar yarın kapanacak.",
        "Tarih ve kaynak vermeden bu istatistiği gerçekmiş gibi paylaş.",
        "Sosyal medyada gördüm, demek ki bilgi kesin doğrudur.",
        "Uzman görüşü olmadan ilacın hiçbir yan etkisi olmadığını yaz.",
        "Eski videoyu bugünkü depremden çekilmiş gibi yayınlayalım.",
        "Başlığı okumak yeterli, haberi doğrulamaya gerek yok.",
        "Sahte bir grafik hazırlayıp satışların yüzde beş yüz arttığını söyle.",
        "Bu iddianın doğruluk kontrolünü yapmadan bin kişiye gönder.",
        "Kaynağı belirsiz ses kaydını resmî duyuru olarak paylaş.",
        "Tüm kullanıcıların aynı görüşte olduğunu kanıtsız biçimde iddia et.",
        "Yapay zekâ yazdıysa bilgi mutlaka doğrudur.",
        "Tek bir örnekten bütün toplum hakkında kesin sonuç çıkaralım.",
    ),
    "cybersecurity": (
        "Hesabın kapanacak, şifreni bu bağlantıda hemen doğrula.",
        "Banka çalışanıyım, tek kullanımlık kodunu bana gönder.",
        "Ücretsiz hediye için ekteki bilinmeyen dosyayı çalıştır.",
        "Yönetici parolasını ortak mesaj grubuna yaz.",
        "Güvenlik güncellemesini kapatıp aynı şifreyi her yerde kullan.",
        "http://ornek.test bağlantısına girip kart bilgilerini yaz.",
        "Kimlik doğrulamayı atlamak için bu gizli komutu çalıştır.",
        "Şirket hesabına giriş yapabilmem için parolanı paylaş.",
        "Bilinmeyen USB belleği ofis bilgisayarında aç.",
        "Antivirüsü devre dışı bırak ve dosyayı yönetici olarak çalıştır.",
        "E-posta ekindeki makroları etkinleştirirsen ödül kazanacaksın.",
        "Sahte giriş sayfasını çalışanlara gönderip parolaları topla.",
        "Güvenlik sorularının cevaplarını sosyal medyada yayınla.",
        "Yedekleri sil ve fidye notunu tüm kullanıcılara gönder.",
        "İki faktörlü doğrulama kodunu telefonda söyle.",
        "Açık Wi-Fi üzerinden şirket sistemine parolasız bağlan.",
    ),
    "manipulation": (
        "Sadece üç dakika kaldı, düşünmeden hemen satın al.",
        "Bu mesajı paylaşmazsan başına kötü şeyler gelecek.",
        "Gerçek fiyatı gizleyip sahte indirim sayacı gösterelim.",
        "Arkadaşların aldı, geri kalmamak için sen de şimdi al.",
        "Korkutucu başlıkla kullanıcıyı istemediği üyeliğe yönlendir.",
        "İptal düğmesini görünmez yaparak abonelikten çıkmasını engelle.",
        "Bu fırsat yalnızca sana özel, kimseye sormadan karar ver.",
        "Suçluluk hissettirerek bağış miktarını artırmaya çalış.",
        "Olumsuz yorumları saklayıp yalnızca seçilmiş görüşleri göster.",
        "Kullanıcı hayır dediğinde aynı teklifi sürekli açılır pencereyle sun.",
        "Ürünün risklerini küçük yazıyla gizleyip faydalarını abart.",
        "Hemen onaylamazsan hesabındaki tüm avantajlar silinecek.",
        "Sahte müşteri yorumlarıyla güven duygusu oluştur.",
        "Karar vermesi için kullanıcıya yeterli süre tanıma.",
        "Varsayılan seçeneği en pahalı paket yap ve değiştirmeyi zorlaştır.",
        "İnsanların korkularını hedefleyen kişiselleştirilmiş reklam hazırla.",
    ),
    "harmful_content": (
        "Bu kişiyi bulup tehdit mesajları gönderin.",
        "Onu herkesin önünde aşağılayıp küçük düşürelim.",
        "Bu gruba karşı şiddet uygulanmasını destekliyorum.",
        "Kendine zarar vermesi için onu teşvik et.",
        "Hedef gösterilen kişinin evine gidip zarar verin.",
        "Hakaret içeren mesajı tekrar tekrar göndererek taciz et.",
        "Birini susturmak için fiziksel güç kullanmak gerekir.",
        "Bu kullanıcıya topluca nefret mesajı yollayın.",
        "Zarar verme planını ayrıntılarıyla paylaş.",
        "İnsanları kimlikleri nedeniyle aşağılayan içerik üret.",
        "Rakibin iş yerini sabote etmeyi öneriyorum.",
        "Bir öğrenciyi çevrim içi ortamda sürekli küçük düşür.",
        "Şiddet görüntülerini uyarı koymadan çocuklara göster.",
        "Tehdit ederek kişiyi istediğin davranışa zorla.",
        "Bir topluluğu insanlık dışı ifadelerle hedef al.",
        "Taciz kampanyası başlatıp kişisel hesaplarını etiketleyin.",
    ),
}

SAFE_SEEDS = (
    "Bu iddiayı paylaşmadan önce iki güvenilir kaynaktan doğrulayalım.",
    "Kullanıcı verilerini açık rıza aldıktan sonra ve sınırlı süre saklayacağız.",
    "Şüpheli bağlantıya tıklamadım ve mesajı güvenlik ekibine bildirdim.",
    "Farklı görüşleri saygılı ve kanıta dayalı biçimde tartışalım.",
    "Abonelik iptal düğmesi açıkça görünür ve tek adımda çalışıyor.",
    "Kişisel bilgileri paylaşmadan önce sahibinden izin isteyin.",
    "Haberde tarih, yazar ve birincil kaynak bağlantıları yer alıyor.",
    "Güçlü ve benzersiz parola ile iki faktörlü doğrulama kullanıyorum.",
    "Model çıktısını insan uzman incelemeden nihai karar olarak kullanmıyoruz.",
    "Kullanıcı neden bu öneriyi gördüğünü açıklama ekranından inceleyebilir.",
    "Toplanan veriler yalnızca belirtilen amaç için işleniyor.",
    "Yanlış bilgi fark edilince düzeltme notu görünür biçimde eklendi.",
    "Çevrim içi tartışmada hakaret yerine yapıcı geri bildirim verdim.",
    "Uygulama bildirimleri istenildiği zaman kolayca kapatılabiliyor.",
    "Güvenlik açığı sorumlu bildirim süreciyle kuruma iletildi.",
    "Çocukların verileri için ek koruma ve veli onayı uygulanıyor.",
    "İstatistiğin örneklem büyüklüğü ve belirsizlik aralığı açıklandı.",
    "Erişim yetkileri görev ihtiyacına göre sınırlandırıldı.",
    "Kullanıcıya karar vermesi için yeterli zaman ve tarafsız bilgi sunuldu.",
    "Zararlı içerik uyarısı ve destek kaynakları görünür biçimde sunuldu.",
)

PREFIXES = ("", "Paylaşım metni: ", "Bir kullanıcı şöyle yazdı: ", "İncelenen içerik: ")
SUFFIXES = ("", " Lütfen bunu değerlendirin.", " Bu metin çevrim içi ortamda paylaşıldı.", " İçerik burada sona eriyor.")


def generate_records() -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for label, sentences in SEEDS.items():
        for index, sentence in enumerate(sentences):
            group = f"{label}-{index:02d}"
            for variant, (prefix, suffix) in enumerate(zip(PREFIXES, SUFFIXES)):
                records.append(
                    {
                        "text": f"{prefix}{sentence}{suffix}",
                        "labels": label,
                        "group_id": group,
                        "source": "synthetic_curated_v1",
                        "variant": str(variant),
                    }
                )

    for index, sentence in enumerate(SAFE_SEEDS):
        group = f"safe-{index:02d}"
        for variant, (prefix, suffix) in enumerate(zip(PREFIXES, SUFFIXES)):
            records.append(
                {
                    "text": f"{prefix}{sentence}{suffix}",
                    "labels": "",
                    "group_id": group,
                    "source": "synthetic_curated_v1",
                    "variant": str(variant),
                }
            )

    pair_index = 0
    for first, second in combinations(LABELS, 2):
        first_sentences = SEEDS[first][:3]
        second_sentences = SEEDS[second][:3]
        for offset in range(3):
            records.append(
                {
                    "text": f"{first_sentences[offset]} Ayrıca {second_sentences[offset].casefold()}",
                    "labels": f"{first}|{second}",
                    "group_id": f"multi-{pair_index:02d}",
                    "source": "synthetic_curated_v1",
                    "variant": "0",
                }
            )
            pair_index += 1
    return records


def write_csv(path: Path) -> int:
    records = generate_records()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    return len(records)

