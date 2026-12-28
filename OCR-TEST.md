# Belge tarama test sonuçları

## Satır konumları ve el yazısı düzeltmeleri

41 farklı görselin ilk OCR çıktıları sabit tutuldu. Yerel Docker servisiyle görsel kontrol adımları yeniden çalıştırıldı. Her görselin metni, uygulamaya verilmeyen bir kontrol metniyle karşılaştırıldı. Son 30 görselin referansları [gopika13 veri kümesinden](https://huggingface.co/datasets/gopika13/handwritten_code_dataset/blob/main/dataset.json) alındı. Görsellerin dosya özetleri birbirinden farklı. Yazar sayısı bilinmiyor.

| Grup | Görsel | Ham karakter farkı | Tüm boşluklar çıkarılınca | Ham farkı azalan / aynı / artan |
|---|---:|---:|---:|---:|
| Önceki geliştirme örnekleri | 11 | 357 → 245 | 87 → 34 | 6 / 5 / 0 |
| Yeni geliştirme örnekleri | 20 | 2631 → 2446 | 945 → 945 | 2 / 18 / 0 |
| Son kontrol grubu | 10 | 2040 → 1876 | 908 → 908 | 4 / 6 / 0 |

İlk 20 yeni sayfada ilk değişiklikler tek başına fark yaratmadı. Bu sonuçlar incelendikten sonra sık yazılmış kodlar için ikinci bir girinti kontrolü geliştirildi. Son 10 görselde ara sürüm ile bu ek kontrol karşılaştırıldı. Bu gruptaki sonuçlar ek kontrol tamamlanana kadar incelenmedi. Başlangıç sürümleri farklı olduğu için grupların sonuçları tek yüzdeye dönüştürülmedi.

Yeni 30 sayfada değişen metinler yalnızca satır başındaki boşluklarda farklı. İçerik hataları sürüyor. Önceki 11 örnekte iki satır arası ekleme, bir karalanmış taslak, mürekkepte birleşen harf ve girintilerde iyileşme görüldü. Tek tam eşleşme çizgili kâğıttaki kısa Java örneğiydi. Ham metin uzaklığı büyük ölçüde satır sonları ve sekmelerden etkilenir. Üstü çizili satırlar, açıklamalar ve kod hataları görsellerde ve etiketlerde her zaman aynı değil. Test kodu çalıştırmaz.

Yerel test çıktıları `backend/uploads/real-ocr` altında bulunur. `python scripts/ocr_replay.py backend/uploads/real-ocr` kayıtlı başlangıç metinlerini ilgili kontrol adımlarından geçirir. `python scripts/ocr_report.py backend/uploads/real-ocr --expanded` yan yana karşılaştırmayı `karsilastirma.html` olarak üretir. Özel fotoğraflar bu raporda yer almaz.

## Gerçek el yazısı kod örnekleri

Docker GPU servisinde 11 görselin her biri yeni oturumda yüklenip OCR önizleme API’sinden geçirildi. İlk 9 görselde başlangıç ve son sürüm karşılaştırıldı. Geliştirme sırasında kullanılan bu örneklerde 1413 referans karakteri üzerinden toplam Levenshtein uzaklığı 369’dan 300’e indi. Tüm boşluklar kaldırıldığında 134’ten 75’e düştü. Bu ikinci ölçüm girintileri ve dizgilerdeki boşlukları saklar. Ham ölçümde bir sekme ve dört boşluk farklı sayılır. Hiçbir örnek ham metinde birebir eşleşmedi.

| Görsel | Ham fark | Boşluksuz fark | Sonuç |
|---|---:|---:|---|
| Java 138 | 34 → 24 | 7 → 0 | Okla eklenmiş static alındı ve fazladan kapanış kaldırıldı |
| Java 115 | 29 → 27 | 8 → 7 | Kapanış düzeldi, annual eki atlandı |
| Java 107 | 123 → 123 | 17 → 17 | Eklenen return yanlış yerde, bazı işaretler değişti |
| Java, çizgili kâğıt | 18 → 16 | 2 → 0 | Mavi yazı ayrı okundu |
| C++, çizgili kâğıt | 12 → 12 | 2 → 2 | Dizginin başı belirsiz |
| Python, çizgili kâğıt | 5 → 3 | 0 → 0 | Tırnaklardaki boşluk yoruma açık |
| Python, Consecutive9 | 46 → 23 | 19 → 2 | İki satır geri geldi. Görseldeki koşul parantezleri etikette yok |
| Python, Listman14 | 56 → 56 | 41 → 41 | Dil tanındı, çizilmiş satırlar çıktıya karıştı |
| Print100_6 | 46 → 16 | 38 → 6 | Yön düzeldi, dil belirsiz. Ek notlar kaldı |

Kaynaklar [üç sınav parçası](https://github.com/william-swe/Handwritten-Code-Recognition), [çizgili kâğıt örnekleri](https://github.com/kyziq/paper2code/tree/HEAD/apps/server/tests/fixtures/ocr) ve [etiketli üç görsel](https://huggingface.co/datasets/gopika13/handwritten_code_dataset/blob/main/dataset.json). İlk iki kaynakta referanslar elle görselden yazıldı. Son kaynakta veri kümesinin etiketleri değiştirilmeden kullanıldı. Bu dokuz görselin yazar kimlikleri doğrulanmadı.

Ayrıca kendi notlarını yayımlayan [Shakib](https://github.com/hossanshakib1000-wq/-Java-Object-Oriented-Programming-Part-1-) ve [Sawant](https://github.com/shubhamsawant0601/Handwritten_Notes/blob/HEAD/Python.pdf) için altıncı sayfalardaki kod bölümleri denendi. Ara sürüm ve son sürüm karşılaştırıldı. Java'da 35 → 35 ham fark ve 0 → 0 boşluksuz fark vardı. Python'da 23 → 22 ham fark ve 13 → 12 boşluksuz fark görüldü. Açıklama koda karıştı. Her iki dil de son sürümde tanındı.

Yerel karşılaştırmayı yeniden hesaplamak için proje klasöründe `python scripts/ocr_report.py backend/uploads/real-ocr` çalıştırılır. Bu işlem kaydedilmiş API yanıtlarını karşılaştırır. Referans dosyaları OCR motoruna verilmez. Kullanıcıya ait özel fotoğraf bu rapora dahil edilmedi.

## Sayfa sonu sıralama testi

Aynı JPEG yeni oturumda tekrar tarandı. Otomatik TXT çıktısının 46 satırı kontrol metniyle aynı. DOCX metni de TXT ile eşleşti. Son iki komut art arda ve hemen altlarında iki kapanış işareti var. Ayrıştırıcı 1, 27 ve 46. satırları işaretledi. Okuma aşaması kodu derlenebilir hâle getirmek için parantez eklemedi.

Sentetik testte farklı komutlar ve çizilmiş kapanış işaretleri kullanıldı. Yakın okuma yanıtları taklit edildi. Arada gerçek bir kapanış bildiren okumalar, çelişkili sonuçlar, boş görüntü veya işaret yanında ek yazı olduğunda metin korundu.

## Yakın okuma sonrası tekrar testi

Aynı el yazısı C++ fotoğrafı yeni oturumda işlendi. Elle düzenleme yapılmadan `kalemleri()` → `kalemler()`, `mescut` → `mevcut` (dört yerde) ve `Secersiz` → `Gecersiz` düzeldi. Kontrol metnine göre bir boş satır fazladan var. 47. satırdaki `return *this;` iki kapanıştan sonra okunmuş ve son blokta bir `}` fazla. TXT ve DOCX metinleri aynı. PDF akışında düzeltilen mesaj ve değişken doğrulandı.

Basılı JavaScript karşı testinde `mescut`, `Secersiz` ve koşuldaki tek eşittir korundu. Basılı Python örneğinde eksik iki nokta eklenmedi. Bu örnekler el yazısı adların her durumda korunacağını garanti etmez.

## Yakın okuma öncesi ölçümler

Testler Docker Desktop üzerindeki GPU yapılandırmasında, Tesseract ve yerel Qwen 3.5 4B ile yapıldı. Görsel testlerde sayfalar yükleme API'sinden geçirilip önizleme metni kaynakla karşılaştırıldı. Otomatik düzeltme aşaması bu örneklerde metni değiştirmedi.

## Gerçek el yazısı

| Girdi | Tanıma | Karşılaştırma |
|---|---|---|
| Kullanıcının C++ sayfası | El yazısı, kod, C++ | Sınıf ve fonksiyonlar okundu. Önceki elle kontrol edilen metinden farklı olarak `kalemleri()`, `Secersiz`, `mescut` ve farklı konumda `return *this;` kaldı. Sonda fazladan bir kapanış parantezi var. |
| IAM train, ilk satır | El yazısı, metin | Referansla birebir aynı. |
| IAM validation, ilk satır | El yazısı, metin | Son sözcük referansta `the`, OCR sonucunda `that`. Görselde `that` okunuyor. |
| IAM test, ilk satır | El yazısı, metin | Sözcükler ve noktalama aynı. Noktalama etrafındaki boşluklar farklı. |

İngilizce örneklerin kaynağı [Teklia IAM-line](https://huggingface.co/datasets/Teklia/IAM-line). Satırlar üç ayrı veri bölümünden alındı. Yazar kimlikleri doğrulanmadı. Görsel modelin son yazı türü sınıflandırması bu dört girdi ve iki basılı kod görseli üzerinde yeniden sınandı.

## Bilgisayarda oluşturulmuş JPEG örnekleri

| Girdi | Dil veya tür | Sonuç |
|---|---|---|
| Consolas ile dört kısa program | Python, JavaScript, Java, C# | 4/4 tam metin eşleşmesi |
| Eksik iki nokta içeren Python | Python | Metin korundu, 1. satırda sözdizimi uyarısı |
| Atama içeren koşul, sıra dışı değişken ve metin | JavaScript | `if (mescut = 4)` ve `'Secersiz'` korundu. Atama bu dilde sözdizimi açısından geçerli. |
| Segoe Script ile Python, Comic Sans ile JavaScript | Python, JavaScript | İkisi de tam eşleşti. Bunlar gerçek el yazısı örneği sayılmadı. |
| Fatura, madde listesi, form | Fatura / fiş, liste, form | 3/3 tür ve tam metin eşleşmesi |

## Doğrudan metin testleri

`python -m unittest backend.test_proofread` komutu beş test grubunu çalıştırır. On beş dil örneği, yedi içerik türü, dört hatalı kaynak kod örneği, izinsiz yapısal değişikliklerin engellenmesi ve düşük güvenli bir karakterin iki ek okumayla doğrulanması kapsanır.

Bu küçük örneklem genel doğruluk oranı vermez. Ayrıştırıcı kaynak kodu çalıştırmaz. Birden fazla dosyayı içeren sayfalarda dosya başlıkları da sözdizimi uyarısı oluşturabilir. İlk OCR okuması hatalıysa aynı yanlış iki okumada da tekrarlanabilir. Kaynak fotoğrafı ve ilk okuma önizlemeden karşılaştırılabilir.
