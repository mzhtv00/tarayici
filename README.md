# Tarayıcı

Telefondan veya bilgisayardan belgeyi aranabilir PDF, Word ve metne dönüştürür. Obje taramasında fotoğrafları eşleştirir, derinliği ve siluetleri birleştirerek STL üretir.

## Teknoloji seçimi

- **React + TypeScript + Vite:** küçük ve hızlı web arayüzü, mobil tarayıcı uyumu.
- **FastAPI + OpenCV:** görsel kabulü, belge perspektif düzeltme ve görüntü iyileştirme.
- **Tesseract OCR (tur+eng) + ReportLab** ile aranabilir PDF oluşturma.
- **python-docx:** OCR metnini düzenlenebilir Word belgesi olarak verme.
- **Docker Compose:** web ve API'yi tek komutla başlatma.
- **QR kod:** telefon tarayıcısını aynı tarama oturumuna bağlama.

## Belge çıktısı

Fotoğraf yüklendiğinde orijinal fotoğrafın üzerinde dört köşe ve yanında siyah-beyaz önizleme görünür. Köşeleri sürükle veya klavyeden ok tuşlarını kullan. Sayfayı sağa ya da sola 90° döndürüp **Uygula** ile kaydet. Çok sayfalı belgelerde her sayfayı ayrı düzenleyebilirsin. **Vazgeç** son kayda döner. **Otomatiğe dön** algılanan köşeleri yeniden seçer. Kırpmayı kaydetmek belgenin önceki metin düzenlemelerini sıfırlar. Önce kenarları kontrol et, sonra metni tanıt.

Telefonda **Galeriden fotoğraf seç** ile belge ve 3D tarama oturumlarına birden fazla fotoğraf ekleyebilirsin. Fotoğraflar galerinin verdiği sırayla yüklenir. Yükleme kesilirse **Kalanları yükle** ile devam edebilirsin. Modelde seçili tek bir bölgeyi düzeltirken bir fotoğraf seçilir.

Belge oturumunda sayfaları yükle veya telefonla çek. İki seçenek arasında geçiş yapmak için tekrar yükleme gerekmez.

- **Siyah-beyaz PDF** seçeneği kenarları algılar, yatay fotoğrafları dikey çevirir ve sayfaları siyah-beyaz olarak çekim sırasıyla kaydeder. Kenarları bulunamayan sayfalar tam olarak kaydedilir. OCR veya Ollama gerekli değildir. Yatay çekimlerde dönüş yönü yazının sayfadaki dağılımından tahmin edilir.
- **Yapay zekâ ile metne dönüştür** seçeneğinde **Metni tanı ve incele** düğmesine bas. Dilersen **Metni düzenle** ile değişiklik yapıp kaydet. PDF veya Word (DOCX) çıktısını indir. Tanıma %100 doğru olmayabilir. Sonucu kaynak görselle karşılaştır.

## El yazısı ve kaynak kod

Windows'ta Ollama'yı aç. Servis çalışmıyorsa PowerShell'de `ollama serve` komutunu açık bırak. `ollama list` çıktısında `qwen3.5:4b` yoksa bir defa `ollama pull qwen3.5:4b` çalıştır. Docker Desktop, Windows'taki Ollama'ya `host.docker.internal:11434` üzerinden bağlanır. 11434 portu başka bir program tarafından kullanılıyorsa Ollama'yı `$env:OLLAMA_HOST='127.0.0.1:11435'; ollama serve` ile 11435 portunda başlatıp proje kökünde `.env` dosyasına `OCR_OLLAMA_URL=http://host.docker.internal:11435` satırını ekleyebilirsin. Docker dışında varsayılan adres `127.0.0.1:11434`. Yerel görsel modeli `OCR_MODEL` ile seçebilirsin.

**Belge tara → Metni tanı ve incele** ile başla. Otomatik mod dört yöndeki okumayı karşılaştırır. Kod yapısı veya çok sayıda düşük güvenli kelime görürse sayfayı yerel görsel modele iletir. El yazısı ve kod modunda model her sayfada kullanılır. Basılı metin modu yalnızca Tesseract kullanır.

Sistem her sayfanın içeriğini sınıflandırır. Görsel model kullanıldığında yazı türünü de tahmin eder. Kod için Python, JavaScript, TypeScript, C, C++, C#, Java, Go, Rust, PHP, Ruby, SQL, Kotlin, Swift ve HTML tanıma kuralları vardır. Kısa veya ortak sözdizimli parçalar belirsiz kalabilir. Tree-sitter metni çalıştırmadan inceler. Satır uyarıları eksik parçalar veya sayfadaki dosya başlıklarından kaynaklanabilir.

Şüpheli metinler ve kod için iki ek görüntü okuması karşılaştırılır. İki okuma da aynı tek karakter farkını gösterirse ve ilk okuma düşük güvenliyse görsel olarak benzer karakterler düzeltilebilir. Bu aşamada kodda doğrulanan adın başka bir yerde geçmesi gerekir.

El yazısı kodda ayrıca yakın okuma yapılır. Tırnak içindeki ifadelerde en az üç farklı Türkçe sözcük tanınırsa Tesseract sözlüğü tek harf farkı olan adaylar önerir. Tek geçen mesaj sözcükleri ve tekrarlanan şüpheli adlar için iki görsel okuma aynı adayı seçerse düzeltme uygulanır. Bazı C++ üye fonksiyonlarının adları iki ayrı kırpımda aday gösterilmeden tekrar okunur. Sayfa sonunda aynı hizadaki iki komutun arasına tek başına kapanış işaretleri girmişse sistem fotoğrafta bu komutların altındaki bağımsız işaretleri sayar. En az iki yakın okuma komutların art arda olduğunu doğrularsa ve işaret sayısı tutarlıysa sıra düzeltilir. Bu adım en fazla bir fazla okunan kapanışı kaldırabilir. Sözdizimine bakarak parantez eklemez. İlk okuma satır sırasını karıştırabilir ve yakın okuma özgün adları yanlış yorumlayabilir. Kodu kullanmadan önce değişiklikleri fotoğrafla karşılaştır. Oturum bağlantısı kaynak görsellere erişim sağlar.

Türkçe el yazısı kodda düşük güvenle okunan birleşik bir adın ilk sözcüğü tırnak içinde de geçiyorsa ilgili satırlar bir arada yeniden okunur. İki görünüm aynı harfi desteklerse ve oluşacak ad kodda zaten geçmiyorsa ilk harf düzeltilebilir. Bu işlem yalnızca bir karakteri değiştirir. Tanıma kesin değildir, özellikle özgün isimlerde kaynak görselle karşılaştırma önerilir.

Sarı işaretler kontrol önerisidir. İşaretlenmemiş bölümlerde de eksik veya eklenmiş satırlar olabilir. Kaynak kodda operatörleri, değişkenleri ve parantezleri asıl sayfayla karşılaştır. **Metni düzelt** ile düzenleyip kaydet ve çıktıları indir. Sayfa eklendiğinde metin yeniden tanınacağı için düzeltmeleri tüm sayfaları ekledikten sonra yap.

## 3D obje taraması

Canlı önizleme U²-Net ile çalışır. Kaydedilen her yeni fotoğrafı [BiRefNet Lite 512](backend/models/README.md) yerelde inceler. Renk geçişleriyle karşılaştırılan sınırlar, nesneye karışan gölgeleri azaltır. BiRefNet çekim ekranında sonuç vermediğinde sistem daha yakın bir kırpma deneyebilir. Model yalnızca nesne sınırlarını ayırır. Fotoğraflar bir yapay zekâ servisine gönderilmez, API anahtarı gerekmez. Önceki oturumlarda kaydedilen sınırlar otomatik değiştirilmez. Yeni sınırlarla taramak için fotoğrafları yeni oturuma yükle.

3D önizlemede **Tüm kareler** kamera konumları ve derinlik ölçümleri için COLMAP kullanır. **Hızlı taslak** iki veya üç görünüşten yaklaşık bir model çıkarır. Elle düzeltilen sınırlar önceliklidir.

**Tüm kareler** modunda dar girintiler için fotoğraflardaki çizgiler farklı açılardan elde edilen derinlik örnekleriyle karşılaştırılır. Eksik noktalarda iki ayrı boyutta görüntü parçaları eşleştirilir. Güven hesabı için en az bir doğrudan derinlik ölçümü gerekir. Kırmızı bölgeler kalırsa nesneyi sabit tutarak bu bölgeleri hem sağdan hem soldan, küçük açı farklarıyla ve yansımasız ışıkta tekrar çek.

Küçük derinlik boşluklarında karşılıklı ölçümler ve yerel bir düzlem uyumu kullanılır. Tek başına tahmin edilen noktalar güvenli sayılmaz. Kırmızı alan yüzdesi modelin düşük güvenli yüzey payıdır, ölçülmüş geometrik hata oranı değildir. **Tekrar çekilecek bölge öner** ile geniş bir zayıf bölgeyi seçebilir veya modelde kendin bir noktaya dokunabilirsin. Referans fotoğrafındaki alanı hafifçe farklı bir açıdan çek.

1. **3D obje tara** seçeneğinden oturumu başlat. Telefonla QR kodunu okut veya masaüstünde birden çok görsel seç. Obje fotoğraflarının uzun kenarı 1920 piksel ile sınırlanır. Toplu yüklemede en fazla üç dosya aynı anda gönderilir.
2. Tek bir nesneyi düz ve kontrastlı bir zemine yerleştir. **Taramayı başlat** ile arka kamera açılır. Sunucu 432 piksele kadar küçük önizlemelerde önce OpenCV ile kontrastı değerlendirir, gerektiğinde [U²-Net küçük modelini](backend/models/README.md) yerel olarak çalıştırır. Önizlemeler kaydedilmez.
3. Önden başla. Yandan ve üstten de göster. Her açıda telefonu kısa süre sabit tut. Sistem uygun kareleri otomatik kaydeder. **Durdur** ile otomatik çekimi duraklatıp elle çekebilir veya **Modeli aç ve düzelt** bağlantısıyla aynı telefondan modele geçebilirsin. **Kontrol et** filtresi elle çekilen veya yüklenen sorunlu kareleri gösterir.
4. Nesne sabitse ilk kamera yönü ön kabul edilir. Obje dönüyorsa **Objeyi çeviriyorum** seçeneğini kullan veya yönü elle belirle. Kamera yönü ancak kullanılabilir bir kareden ve sensör ya da elle seçilen açıdan gelir. Yön ölçümü yüzey kapsamasını göstermez.
5. Çekimi durdur. **3D önizleme → Tüm kareler** bölümünde fotoğraf sayısını taşıyan işlem düğmesine bas. Bu işlem için nesne sınırı bulunan en az dört kare gerekir. Birbirine yakın açılarla nesnenin çevresini birkaç farklı yükseklikten çek. Sabit ışık ve odak kullan. Parlama, aşırı bulanıklık ve boş yüzeyler eşleşmeyi zorlaştırır.
6. İşlem ilerledikçe aşama ve fotoğraf çifti sayısı gösterilir. İşlem sırasında yeni fotoğraf eklemek veya sınır değiştirmek mevcut hesaplamayı durdurur. Yeni çekimleri bitirdikten sonra tekrar başlat. Sayfayı kapatsan da yerel sunucu çalıştığı sürece işlem devam eder.
7. **Derinlik** işaretli fotoğraflarda nesne üzerinde geçerli stereo örnekler bulundu. **Yalnızca sınır** işaretli kareler, derinlikleri güvenilir olmadığı için dış şekli sınırlar. **Eşleşmedi** işaretli fotoğraflar modele katılmaz. İlk çekimde verilen uyarı ile son eşleştirme sonucu farklı olabilir.
8. Modeli sürükleyerek döndür ve büyüteçle incele. Hatalı karede **Düzelt** düğmesini aç. **Ekle** veya **Sil** ile maskeyi değiştir. **Modele uygula** hazır stereo model için kamera konumlarını ve derinlikleri yeniden hesaplar. **İlk sınıra dön** düzenlemeyi kaldırır. İçeriden silinen alan modelde delik açabilir.
9. **Model uzunluğu** alanına nesnenin uzun ekseninin gerçek ölçüsünü milimetre olarak gir. Başlangıç değeri 100 mm’dir. **STL indir** önizlemeyle aynı ölçekteki modeli verir.

### İşaretli kâğıtla tarama

Düz siyah veya desensiz nesnelerde fotoğraflardan kamera yeri bulmak zordur. İşaretli kâğıt bu işi kolaylaştırır, nesnenin gerçek uzunluğunu ve masanın yüksekliğini de verir.

1. http://localhost:8080/api/mat.pdf adresini aç (geliştirme modunda terminaldeki **Local** adresinin sonuna `/api/mat.pdf` ekle). A4 kâğıda **%100 / gerçek boyut** ile yazdır.
2. Altındaki çizgiyi cetvelle ölç. 100 mm değilse model ölçüsü de aynı oranda sapar.
3. Kâğıdı düz bir yere koy, nesneyi ortadaki boş alana yerleştir. **Tarama bitene kadar nesneyi kâğıdın üzerinde oynatma.** Nesneyi çevirmek istersen kâğıtla birlikte çevir.
4. Farklı yüksekliklerden, nesnenin çevresinde en az 20 fotoğraf çek. Her karede kâğıttan en az beş işaret görünsün.

Karelerin en az %40'ında işaretler okunursa kamera konumları kâğıttan hesaplanır ve ölçülen uzunluk **Model uzunluğu** alanına yazılır. Nesnenin kâğıtta yer değiştirdiği anlaşılırsa işaretler kullanılmaz ve normal eşleştirme yapılır. Kâğıda değen yüz düz kabul edilir. Alttaki girintiler için nesneyi ters çevirip ayrı bir tarama yap.

`GET /api/sessions/<kimlik>/reconstruction` yanıtında `measuredLength` ölçülen uzunluğu (mm), `unseenAreaPercent` ise hiçbir fotoğrafta görünmeyen yüzeyin payını verir. İkinci sayı yüksekse nesnenin bir yanı, çoğunlukla altı, çekilmemiştir ve orada ölçü yanlış olabilir.

### Ayrıntılı modelin çalışma koşulları

**Tüm kareler** için NVIDIA GPU ve COLMAP’ın ALIKED ve LightGlue destekli sürümü gerekir. Windows üzerinde yerel API, CUDA destekli COLMAP 4.2.1 ile denendi. Gerekirse `SCAN_COLMAP` ortam değişkenine çalıştırılabilir dosyanın tam yolunu ata. Docker ile çalıştırırken aşağıdaki GPU yapılandırmasını kullan.

### Docker ile ayrıntılı 3D tarama

Windows'ta NVIDIA sürücüsü ve WSL 2 tabanlı Docker Desktop Linux motoru çalışırken proje kökünde PowerShell aç.

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec backend nvidia-smi -L
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec backend colmap -h
```

Node.js kuruluysa ilk komutun kısayolu `npm run docker:gpu`. Tarayıcıda http://localhost:8080 adresini aç. **3D obje tara → Tüm kareler** ile fotoğrafları işle. İlk çalıştırmada COLMAP model ağırlıklarını internetten indirir. Model önbelleği `colmap-cache`, taramalar `scan-data` biriminde kalır. Windows'taki `backend/uploads` klasörü ayrı tutulur.

GPU yapılandırması yalnızca arka ucu değiştirir. ALIKED ve LightGlue işlemcide, PatchMatch derinlik ölçümü NVIDIA GPU'da çalışır. Günlükleri `docker compose logs -f backend` ile izle. Durdurmak için `docker compose stop`, tekrar açmak için `docker compose start` kullan. Tekrar derlerken iki Compose dosyasını da belirt. Yalnızca temel dosya ile `up --build` çalıştırmak GPU desteği olmayan kuruluma döner.

Arka uç [COLMAP nesne maskeleri](https://colmap.github.io/faq.html#mask-image-regions) ile eşleştirme yapar. Döndürülmüş kareleri birleştirmek için SIFT eşleşmelerini ekler. Kamera konumlarını çözer, ekran kartında PatchMatch çalıştırır ve [derinlik haritalarını](https://colmap.github.io/format.html#depth-and-normal-maps) sınırlarla ortak bir hacimde birleştirir. Ayrı çekim grupları varsa yönleri, renkleri ve siluetleri karşılaştırır. Kamera konumları ve derinlikler oturum klasöründe saklanır. Yeni fotoğraf eklendiğinde hesaplama yenilenir.

Yüzey ayrıntısı için aynı bölgenin birden fazla açıdan görünmesi gerekir. Örtülü veya yansımalı bölgeler, tekrarlayan desenler ve düz renkli yüzeyler ölçüm hatasına yol açabilir. Üst ve alt yüz ayrı çekildiyse aralarında ortak yan yüzlerin bulunduğu geçiş kareleri çek. Algılanamayan yüzeyler yaklaşık tamamlanır. Geometrik doğruluk için bir referans ölçüsüyle kontrol et.

### Hızlı taslak

**Hızlı taslak** sekmesi, iki veya üç dik görünüşün siluetlerini kesiştirir. Üst görünüşte nesnenin önü aşağıya, yan görünüşte sağa baksın. İsteğe bağlı ön görünüşte taban altta olsun. Gerekirse kareleri seç veya döndür. Bu seçenek GPU gerektirmez ve yüzey derinliğini ölçmez.

Obje oturumunu tekrar açmak için masaüstündeki adresi `#` sonrasındaki kimlikle birlikte sakla. Dosyalar, algılama sonuçları ve son STL seçimleri `backend/uploads` altında saklanır. Oturum bağlantısı fotoğraflara erişim sağlar.

## Çalıştırma

Telefon ve bilgisayar aynı Wi-Fi ağındayken `npm run docker:gpu` veya Windows başlatıcısı bilgisayarın özel ağ adresini QR kod için otomatik seçer. Ağ değişirse başlatıcıyı tekrar çalıştır. Doğrudan Docker Compose kullanıyorsan bilgisayarda uygulamayı Wi-Fi IP adresiyle aç veya `SCAN_PUBLIC_URL` ortam değişkenini ayarla. HTTP üzerinden telefonun fotoğraf çekme ve yükleme seçenekleri çalışır. Tarayıcı içinde canlı kamera için HTTPS gerekir. Misafir ağlarında cihazlar arası bağlantı engellenebilir.

Windows’ta Docker imajları önceden oluşturulduysa proje dizininde PowerShell ile `.\sunum.ps1` çalıştır. Bu komut yerel GPU sürümünü yeniden derlemeden başlatır ve API, OCR modeli ve ekran kartını kontrol eder. Önceden oluşturulmuş CPU imajları için `.\sunum.ps1 -Cpu` kullan. Kod değişikliklerinden sonra önce ilgili Docker imajlarını yeniden oluştur. Bilgisayarda http://localhost:8080 üzerinden dosya yükleyebilirsin. Telefonla canlı çekim için bilgisayarda HTTPS adresini aç.

Docker ile:

```sh
docker compose up --build
```

Web arayüzü `http://localhost:8080` adresinde açılır. Telefon kamerası tarayıcıda güvenli bağlam (HTTPS veya localhost) gerektirir. Telefonu QR ile bağlamak için uygulamayı HTTPS alan adı üzerinden sunun; bilgisayarın LAN IP'sini HTTP ile kullanmak çoğu telefonda kamera izni vermez.

Yerel geliştirmede proje kök klasöründe tek terminalden başlatın:

```powershell
npm run dev
```

Bu komut FastAPI ve Vite arayüzünü birlikte başlatır. İlk kurulumda proje kökünde `npm install` ve `python -m pip install -r backend/requirements.txt` komutlarını çalıştırın. Docker dışında BiRefNet Lite için Python 3.11 veya üstüyle bir kez `python backend/install_segmenter.py` çalıştırın. Docker imajı oluşturulurken bu adım otomatik yapılır. OCR için Tesseract 5 ile `tur` ve `eng` dil verileri gerekir. Tarayıcıda terminalin verdiği **Local** adresini açın. `http://127.0.0.1:8000/api/health` yanıtındaki `segmenter` alanı etkin nesne algılayıcısını gösterir.

QR, geliştirme modunda bilgisayarın Wi-Fi/Ethernet IP adresini kullanır; telefon ve bilgisayar aynı ağa bağlı olmalı. Canlı kamera tarayıcı izni için HTTPS istediğinden, `http://192.168...` ile telefon sayfası açılsa bile kamera engellenebilir. HTTPS tüneli/alan adı kullanıyorsanız Vite portunu sabitleyip başlamadan önce PowerShell'de ayarlayın: `$env:SCAN_PORT='5173'; $env:SCAN_PUBLIC_URL='https://alan-adiniz'; npm run dev`. QR bu HTTPS adresini kullanır. Üretimde HTTPS reverse proxy arkasında çalıştırın.

### Telefonda HTTPS ile tarama (Windows, geçici test adresi)

Cloudflare Quick Tunnel hesap veya alan adı olmadan geçici `trycloudflare.com` HTTPS adresi verir. Bu adres geçicidir; terminal kapanınca tünel kapanır. Tünel URL'si olan herkes yerel geliştirme sunucusuna erişebilir, bu yüzden gerçek/özel belgelerle test etmeyin.

1. PowerShell'de `winget install -e --id Cloudflare.cloudflared` komutuyla `cloudflared` kurun. Kurulum bitince PowerShell'i kapatıp yeniden açın; `cloudflared --version` çalıştığını doğrular. Cloudflare, Windows sürümünü resmi indirme sayfasında da sunuyor.
2. Eski Vite terminalini `Ctrl+C` ile kapatın. Proje kökünde PowerShell terminal 1'de uygulamayı başlatın:

   ```powershell
   $env:SCAN_PORT='5173'
   npm run dev
   ```

   `[api] Backend is ready` ve Vite'ın `localhost:5173` satırlarını bekleyin.
3. İkinci PowerShell terminalinde tüneli açın:

   ```powershell
   cloudflared tunnel --url http://127.0.0.1:5173
   ```

   Çıktıda `https://....trycloudflare.com` benzeri adres görünür. Tünel terminalini açık bırakın.
4. İlk terminalde `Ctrl+C` ile uygulamayı durdurup HTTPS adresini QR'a tanıtın. `....` kısmını kendi tünel adresinle değiştir:

   ```powershell
   $env:SCAN_PORT='5173'
   $env:SCAN_PUBLIC_URL='https://....trycloudflare.com'
   npm run dev
   ```

5. Bilgisayarda da aynı `https://....trycloudflare.com` adresini aç. Tarama oturumu başlat; QR artık localhost yerine bu HTTPS adresini taşır. Telefonla QR'ı okut ve kamera iznini ver. Tünel ve uygulama terminallerini açık tut.

Yeni bir Quick Tunnel başlattığında URL değişir; 4. adımdaki `SCAN_PUBLIC_URL` değerini yeni URL ile güncelle. Vite, tünel host adını yalnızca bu adrese izin verecek şekilde kabul eder.

## Şu an çalışan akış

1. Belge veya obje oturumu açılır. Telefonun erişebildiği bir adreste masaüstünde QR gösterilir. Yerel `localhost` bağlantısında aynı cihazın kamerası ve dosya yükleme seçenekleri kullanılabilir.
2. Telefon QR bağlantısını açar, kamera izni alır ve JPEG görüntüyü API'ye yükler. Obje ekranında dosya seçerek birden fazla görseli toplu yüklemek de mümkündür.
3. Basılı sayfalarda PDF, görüntü üzerinde aranabilir metin katmanı içerir. Görsel modelle okunan veya elle düzeltilen sayfalar seçilebilir dijital metin olarak dizilir. Word ve TXT çıktıları aynı metni kullanır.
4. Oturum bağlantısını gizli tutun. Belge fotoğrafları, kırpma ayarları, kaydedilmiş metin ve obje taramaları Docker veri biriminde kalır. Bağlantıyı yeniden açıp metin seçeneğine geçtiğinizde son kayıt yüklenir. Yeni sayfa eklendiğinde veya kırpma değiştiğinde metni yeniden tanıtın. Eski sürüme ait indirme bağlantıları artık geçerli olmaz.

## Güvenlik ve saklama

Uygulama ev veya okul ağı için tasarlandı. Tarama bağlantısını bilen herkes o taramanın fotoğraflarını görebilir. İnternete açacaksan HTTPS kullan ve bir erişim kodu belirle. Ayarları proje kökündeki `.env` dosyasına yaz:

| Ayar | Anlamı |
|---|---|
| `SCAN_ACCESS_CODE` | Yeni tarama açmak için kod ister. Tarayıcı parola penceresi açar, kullanıcı adı boş kalabilir. QR ile bağlanan telefondan istenmez. Boşsa kapalıdır. |
| `SCAN_KEEP_DAYS` | Bu kadar gündür değişmeyen taramaları **kalıcı olarak siler**. `0` hiçbirini silmez. |
| `SCAN_MAX_SESSIONS` | Saklanabilecek en fazla tarama sayısı. Varsayılan 500. |

Bir taramayı bütün dosyalarıyla kalıcı olarak silmek için PowerShell'de adresteki `#` işaretinden sonraki kimliği kullan:

```powershell
Invoke-RestMethod -Method Delete http://localhost:8080/api/sessions/KIMLIK
```

Tek fotoğraf veya sayfa silmek için `DELETE /api/sessions/KIMLIK/captures/NUMARA?revision=SURUM` kullanılır. `SURUM`, `GET /api/sessions/KIMLIK` yanıtındaki `revision` değeridir. Bir taramada en fazla 200 fotoğraf olabilir.

JPEG, PNG ve WebP yanında iPhone'un HEIC fotoğrafları da sunucuda okunur.

## Doğrulama

`.github/workflows/test.yml` her gönderimde sunucu testlerini Tesseract ile birlikte çalıştırır ve arayüzü derler.

Çalışan Docker servislerinde PowerShell ile aşağıdaki kontrolleri çalıştırabilirsiniz. HTTP testi iki örnek oturum oluşturur, sentetik görselleri yükler ve Nginx üzerinden çıktıların içeriğini kontrol eder.

```powershell
npm run build
docker compose exec -T backend python -m unittest discover
Get-Content -Raw -Encoding UTF8 scripts/check_api.py | docker compose exec -T backend python -
```

HTTP testi basılı metin tanımayı, kırpma ve sürüm çakışmalarını, metin düzenlemeyi, PDF, Word ve TXT çıktılarını, obje maskelerini ve hızlı STL üretimini kapsar. Fiziksel kamera ve ayrıntılı COLMAP işlemi ayrıca denenmelidir.

Hazır bir ayrıntılı modeli değiştirmeden kontrol etmek için son komutta `python -` sonrasına oturum kimliğini ekleyin. Bu seçenek fotoğraf sayısını, STL geometrisini, 125 mm ölçekli indirmeyi ve yüzey güven haritasını denetler.
