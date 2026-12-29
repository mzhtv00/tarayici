# Tarayıcı

Telefon veya bilgisayar tarayıcısından belge ve nesne tarayabilirsin. Belgeleri siyah-beyaz PDF olarak kaydedebilir, tanınan metni düzenleyip PDF, DOCX veya TXT olarak indirebilirsin. Nesne fotoğraflarından STL modeli oluşturabilir, zayıf bölgeleri yeniden çekebilirsin.

**İlk kez kuruyorsan** aşağıdaki 1–5. adımları sırayla uygula. **Daha önce kurduysan** [sonraki açılışlara](#sonraki-açılışlar) geç. Komutlar Windows PowerShell içindir.

## İlk kurulum

### 1. Kullanacağın özellikleri seç

| İhtiyaç | Kurulum |
|---|---|
| Görüntü PDF, basılı metin tanıma, hızlı 3D taslak | Temel Docker kurulumu (CPU) |
| Fotoğraflardan ayrıntılı derinlik ölçümü ve STL | NVIDIA GPU destekli Docker kurulumu (COLMAP) |
| El yazısı, kod okuma ve 3D yüz hizalama desteği | Seçtiğin kuruluma ek olarak yerel Ollama ve `qwen3.5:4b`. Yüz hizalama ayrıntılı 3D işleminde kullanılır. |

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) kur ve aç. Windows'ta WSL 2 tabanlı Linux kapsayıcılarını kullan. GPU seçeneği için CUDA destekli NVIDIA ekran kartı ve uygun Windows sürücüsü gerekir.
- Git ile indireceksen [Git for Windows](https://git-scm.com/download/win) kur. ZIP kullanıyorsan Git gerekmez.
- Docker ile çalışırken bilgisayara ayrıca Python, Node.js, Tesseract veya COLMAP kurman gerekmez. İlk derleme ve model indirmeleri için internet gerekir. Yerel modeller için ücretli API anahtarı gerekmez.

PowerShell'i aç ve Docker bağlantısını kontrol et.

```powershell
docker version
docker compose version
```

İlk komutta hem `Client` hem `Server` bilgisi görünmeli. Sunucuya erişilemiyorsa Docker Desktop'ın açılmasını bekle.

### 2. Projeyi indir ve klasörü aç

**Git ile** aşağıdaki komutları çalıştır.

```powershell
git clone https://github.com/mzhtv00/tarayici.git
Set-Location .\tarayici
```

**ZIP ile** [main dalını indir](https://github.com/mzhtv00/tarayici/archive/refs/heads/main.zip), arşivi çıkar ve içinde `docker-compose.yml` bulunan klasörde Terminal aç. Arşivin dış klasöründe kalma.

Sonraki komutları bu klasörde çalıştır. Aşağıdaki kontrol `True` döndürmeli.

```powershell
Test-Path .\docker-compose.yml
```

İlk kurulumda `.env` oluşturmak zorunlu değil. Docker, taramaları proje adına bağlı bir veri biriminde saklar. Kurduktan sonra klasörün adını değiştirirsen farklı bir veri birimi açılabilir.

### 3. İsteğe bağlı yerel yapay zekâyı hazırla

[Ollama](https://ollama.com/download/windows) uygulamasını Windows'a kur ve aç. PowerShell'i yeniden açtıysan proje klasörüne dön.

```powershell
ollama pull qwen3.5:4b
ollama list
```

Listede `qwen3.5:4b` görünmeli. Modeli bir kez indirmek yeterli. Bağlantı hatası alırsan ayrı bir PowerShell penceresinde `ollama serve` çalıştır, pencereyi açık bırak ve ilk pencereden tekrar dene. Ollama zaten çalışıyorsa ikinci kez başlatma.

### 4. Docker imajlarını oluştur ve çalıştır

**Aşağıdaki iki seçenekten yalnızca birini çalıştır.** İlk derlemede bağımlılıklar ve BiRefNet Lite modeli indirilir. Windows başlatıcısı bu derlemeyi yapmaz.

#### A. NVIDIA GPU ile ayrıntılı 3D

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec -T backend nvidia-smi -L
docker compose -f docker-compose.yml -f docker-compose.gpu.yml exec -T backend colmap -h
```

İkinci komutta ekran kartının adı, üçüncü komutta CUDA destekli COLMAP bilgisi görünmeli. GPU kurulumu belge taramayı da içerir. İlk ayrıntılı taramada ek eşleştirme modelleri indirilebilir.

#### B. Temel kurulum (CPU)

```powershell
docker compose up --build -d
```

Bu kurulumda COLMAP bulunmaz. Belge tarama ve **Hızlı taslak** kullanılabilir. Ayrıntılı taramada yalnızca dış hatlardan yaklaşık model çıkabilir.

### 5. Çalıştığını doğrula

```powershell
docker compose ps
(Invoke-RestMethod http://localhost:8080/api/health).ok
```

`backend` ve `web` çalışıyor olmalı. Sağlık kontrolü `True` döndüğünde [uygulamayı aç](http://localhost:8080). Bu kontrol API'yi doğrular. Ollama'yı ayrıca denemek için **Belge tara** ile örnek bir el yazısı yükle ve metni tanıt. İlk denemede Ollama kullanmadan **Siyah-beyaz PDF** de indirebilirsin.

## Sonraki açılışlar

- **GPU ve Ollama kurulu Windows bilgisayarda** proje içindeki [Tarayici-Sunum.bat](Tarayici-Sunum.bat) dosyasına çift tıkla. Masaüstünden kullanmak için dosyaya kısayol oluştur. Başlatıcı Docker Desktop ve Ollama'yı kontrol eder, gerekirse başlatır, uygulamayı açar ve Docker içinden modele deneme isteği gönderir. **Sunuma hazir** mesajını bekle. Eksik imaj veya model indirmez.
- **CPU ve Ollama kullanıyorsan** proje klasöründe `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\sunum.ps1 -Cpu -OpenBrowser` çalıştır. BAT varsayılan olarak GPU seçer.
- **Ollama kullanmıyorsan** Docker Desktop'ı aç, daha önce durdurduğun kapsayıcılar için `docker compose start` çalıştır ve [localhost:8080](http://localhost:8080) adresine git.
- **Durdurmak için** `docker compose stop` çalıştır. Taramaları korumak istiyorsan veri birimlerini silme.
- **Güncellemek için** Git ile kurduysan `git pull --ff-only` çalıştır ve 4. adımdaki kendi derleme komutunu tekrarla. GPU kullanıyorsan iki Compose dosyasını da belirt. ZIP ile kurduysan yeni sürümü indirirken önceki proje adını ve yerel ayarlarını koru.

## Telefonu QR kodla bağlama

### Aynı ağdan galeriyi kullanma

1. Bilgisayar ve telefonu aynı Wi-Fi ağına bağla. Bilgisayarda `ipconfig` çalıştırıp etkin ağ bağdaştırıcısının IPv4 adresini bul.
2. Bilgisayarda örneğin `http://192.168.1.20:8080` adresini kendi IP adresinle aç. Alternatif olarak uygulama IP adresini sorarsa o alana yaz.
3. Belge veya obje oturumu başlat. Telefonla QR kodu okut. **Galeriden fotoğraf seç** ile birden fazla fotoğraf yükleyebilirsin.
4. Bağlantı kurulmazsa aynı adresi telefon tarayıcısında doğrudan dene. Misafir ağları cihazlar arası erişimi engelleyebilir. Telefonda `localhost` telefonun kendisidir. `0.0.0.0` sunucunun dinleme adresidir.

### Canlı kamera için HTTPS

Telefon tarayıcısı canlı kamera izni için HTTPS isteyebilir. Kendi HTTPS adresin varsa bilgisayarda o adresi açarak QR oluştur. Geçici bir deneme için aşağıdaki yöntem Docker'daki uygulamayı dışarıya açar. **Özel belgeler kullanma, oturum bağlantısını paylaşma ve önce erişim kodu ayarla.** [Güvenlik ve saklama](#güvenlik-ve-saklama) bölümüne bak.

1. PowerShell'de `winget install -e --id Cloudflare.cloudflared` çalıştır. Yeni bir terminalde `cloudflared --version` ile kontrol et.
2. Uygulama çalışırken `cloudflared tunnel --url http://127.0.0.1:8080` komutunu çalıştır.
3. Terminalde çıkan `https://…trycloudflare.com` adresini **bilgisayarda** aç. Bu sayfadan yeni oturum başlat, QR kodu telefonla okut ve kamera izni ver.
4. Tünel penceresini kullanım boyunca açık tut. Bitince `Ctrl+C` ile kapat. Yeni tünelde adres değişirse QR kodu yeniden oluştur.

## Sorun giderme

| Belirti | Kontrol |
|---|---|
| Compose dosyası veya `package.json` bulunamadı | Proje klasörünü aç. `Get-ChildItem` çıktısında iki dosyayı da görmelisin. |
| Site açılmıyor veya API çevrimdışı | Docker Desktop'ı aç. `docker compose ps` ve `docker compose logs --tail 50 backend web` çalıştır. Docker arayüzü 8080 portundadır. |
| Ollama bağlantısı reddedildi | `(Invoke-RestMethod http://127.0.0.1:11434/api/tags).models.name` ile kontrol et. Yanıt yoksa Ollama'yı aç. Model eksikse 3. adımı tekrarla. |
| `ollama serve` port kullanımda diyor | Önce yukarıdaki adresi kontrol et. Model listesi geliyorsa çalışan sunucuyu kullan. |
| Docker içinden Ollama'ya erişilemiyor | Docker Desktop'ta iki servis adresi de varsayılan olarak `http://host.docker.internal:11434` kullanır. Özel port kullanıyorsan aşağıdaki ayarları kontrol et. |
| GPU bulunamıyor veya yalnızca yaklaşık model oluşuyor | 4A'daki iki kontrolü çalıştır. GPU çalışıyorsa örtüşen, net ve farklı açılı kareler ekle. |
| İnternetsiz sunumda model eksik | Önceden internet varken hem el yazısı hem ayrıntılı 3D işlemini bir kez tamamla. Başlatıcı hazır imajları ve yerel modeli kullanır. |

## Belge çıktısı

Fotoğraf yüklendiğinde orijinal fotoğrafın üzerinde dört köşe ve yanında siyah-beyaz önizleme görünür. Köşeleri sürükle veya klavyeden ok tuşlarını kullan. Sayfayı sağa ya da sola 90° döndürüp **Uygula** ile kaydet. Çok sayfalı belgelerde her sayfayı ayrı düzenleyebilirsin. **Vazgeç** son kayda döner. **Otomatiğe dön** algılanan köşeleri yeniden seçer. Kırpmayı kaydetmek belgenin önceki metin düzenlemelerini sıfırlar. Önce kenarları kontrol et, sonra metni tanıt.

Telefonda **Galeriden fotoğraf seç** ile belge ve 3D tarama oturumlarına birden fazla fotoğraf ekleyebilirsin. Fotoğraflar galerinin verdiği sırayla yüklenir. Yükleme kesilirse **Kalanları yükle** ile devam edebilirsin. Modelde seçili tek bir bölgeyi düzeltirken bir fotoğraf seçilir.

Belge oturumunda sayfaları yükle veya telefonla çek. İki seçenek arasında geçiş yapmak için tekrar yükleme gerekmez.

- **Siyah-beyaz PDF** seçeneği kenarları algılar, yatay fotoğrafları dikey çevirir ve sayfaları siyah-beyaz olarak çekim sırasıyla kaydeder. Kenarları bulunamayan sayfalar tam olarak kaydedilir. OCR veya Ollama gerekli değildir. Yatay çekimlerde dönüş yönü yazının sayfadaki dağılımından tahmin edilir.
- **Yapay zekâ ile metne dönüştür** seçeneğinde **Metni tanı ve incele** düğmesine bas. Dilersen **Metni düzenle** ile değişiklik yapıp kaydet. PDF veya Word (DOCX) çıktısını indir. Tanıma %100 doğru olmayabilir. Sonucu kaynak görselle karşılaştır.

## El yazısı ve kaynak kod

**Belge tara → Metni tanı ve incele** ile başla. Otomatik mod dört yöndeki okumayı karşılaştırır. Kod yapısı veya çok sayıda düşük güvenli kelime görürse sayfayı yerel görsel modele iletir. El yazısı ve kod modunda model her sayfada kullanılır. Basılı metin modu yalnızca Tesseract kullanır.

Sistem her sayfanın içeriğini sınıflandırır. Görsel model kullanıldığında yazı türünü de tahmin eder. Kod için Python, JavaScript, TypeScript, C, C++, C#, Java, Go, Rust, PHP, Ruby, SQL, Kotlin, Swift ve HTML tanıma kuralları vardır. Kısa veya ortak sözdizimli parçalar belirsiz kalabilir. Tree-sitter metni çalıştırmadan inceler. Satır uyarıları eksik parçalar veya sayfadaki dosya başlıklarından kaynaklanabilir.

Şüpheli metinler ve kod için iki ek görüntü okuması karşılaştırılır. İki okuma da aynı tek karakter farkını gösterirse ve ilk okuma düşük güvenliyse görsel olarak benzer karakterler düzeltilebilir. Bu aşamada kodda doğrulanan adın başka bir yerde geçmesi gerekir.

El yazısı kodda ayrıca yakın okuma yapılır. Tırnak içindeki ifadelerde en az üç farklı Türkçe sözcük tanınırsa Tesseract sözlüğü tek harf farkı olan adaylar önerir. Tek geçen mesaj sözcükleri ve tekrarlanan şüpheli adlar için iki görsel okuma aynı adayı seçerse düzeltme uygulanır. Bazı C++ üye fonksiyonlarının adları iki ayrı kırpımda aday gösterilmeden tekrar okunur. Sayfa sonunda aynı hizadaki iki komutun arasına tek başına kapanış işaretleri girmişse sistem fotoğrafta bu komutların altındaki bağımsız işaretleri sayar. En az iki yakın okuma komutların art arda olduğunu doğrularsa ve işaret sayısı tutarlıysa sıra düzeltilir. Bu adım en fazla bir fazla okunan kapanışı kaldırabilir. Sözdizimine bakarak parantez eklemez. İlk okuma satır sırasını karıştırabilir ve yakın okuma özgün adları yanlış yorumlayabilir. Kodu kullanmadan önce değişiklikleri fotoğrafla karşılaştır. Oturum bağlantısı kaynak görsellere erişim sağlar.

Türkçe el yazısı kodda düşük güvenle okunan birleşik bir adın ilk sözcüğü tırnak içinde de geçiyorsa ilgili satırlar bir arada yeniden okunur. İki görünüm aynı harfi desteklerse ve oluşacak ad kodda zaten geçmiyorsa ilk harf düzeltilebilir. Bu işlem yalnızca bir karakteri değiştirir. Tanıma kesin değildir, özellikle özgün isimlerde kaynak görselle karşılaştırma önerilir.

Sarı işaretler kontrol önerisidir. İşaretlenmemiş bölümlerde de eksik veya eklenmiş satırlar olabilir. Kaynak kodda operatörleri, değişkenleri ve parantezleri asıl sayfayla karşılaştır. **Metni düzelt** ile düzenleyip kaydet ve çıktıları indir. Sayfa eklendiğinde metin yeniden tanınacağı için düzeltmeleri tüm sayfaları ekledikten sonra yap.

## 3D obje taraması

Canlı önizleme U²-Net ile çalışır. Kaydedilen her yeni fotoğrafı [BiRefNet Lite 512](backend/models/README.md) yerelde inceler. Renk geçişleriyle karşılaştırılan sınırlar, nesneye karışan gölgeleri azaltır. BiRefNet çekim ekranında sonuç vermediğinde sistem daha yakın bir kırpma deneyebilir. Model yalnızca nesne sınırlarını ayırır. Varsayılan ayarlarda görseller yerelde işlenir. Önceki oturumlarda kaydedilen sınırlar otomatik değiştirilmez. Yeni sınırlarla taramak için fotoğrafları yeni oturuma yükle.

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
9. **Model uzunluğu** alanına nesnenin uzun ekseninin gerçek ölçüsünü milimetre olarak gir. Ölçüm yoksa başlangıç değeri 100 mm’dir. **STL indir** önizlemeyle aynı ölçekteki modeli verir.

### İşaretli kâğıtla tarama

Düz siyah veya desensiz nesnelerde fotoğraflardan kamera yeri bulmak zordur. İşaretli kâğıt bu işi kolaylaştırır, nesnenin gerçek uzunluğunu ve masanın yüksekliğini de verir.

1. http://localhost:8080/api/mat.pdf adresini aç (geliştirme modunda terminaldeki **Local** adresinin sonuna `/api/mat.pdf` ekle). A4 kâğıda **%100 / gerçek boyut** ile yazdır.
2. Altındaki çizgiyi cetvelle ölç. 100 mm değilse model ölçüsü de aynı oranda sapar.
3. Kâğıdı düz bir yere koy, nesneyi ortadaki boş alana yerleştir. **Tarama bitene kadar nesneyi kâğıdın üzerinde oynatma.** Nesneyi çevirmek istersen kâğıtla birlikte çevir.
4. Farklı yüksekliklerden, nesnenin çevresinde en az 20 fotoğraf çek. Her karede kâğıttan en az beş işaret görünsün.

Karelerin en az %40'ında işaretler okunursa kamera konumları kâğıttan hesaplanır ve ölçülen uzunluk **Model uzunluğu** alanına yazılır. Nesnenin kâğıtta yer değiştirdiği anlaşılırsa işaretler kullanılmaz ve normal eşleştirme yapılır. Kâğıda değen yüz düz kabul edilir. Alttaki girintiler için nesneyi ters çevirip ayrı bir tarama yap.

`GET /api/sessions/<kimlik>/reconstruction` yanıtında `measuredLength` ölçülen uzunluğu (mm), `unseenAreaPercent` ise hiçbir fotoğrafta görünmeyen yüzeyin payını verir. İkinci sayı yüksekse nesnenin bir yanı, çoğunlukla altı, çekilmemiştir ve orada ölçü yanlış olabilir.

### Yüz hizalama ve derinlik

Kamera konumları tek bir grupta eşleşmediğinde ve işaretli kâğıt kullanılmadığında sistem yerel Ollama'dan üst, alt ve yan yüz tahminleri alabilir. Aynı gruptaki çekimleri, görüntü benzerliğini ve ölçülmüş yüzeylerin renklerini karşılaştırır. Bu kontroller ön ve arka görünümlerin aynı yöne yerleşmesini azaltır. Simetrik veya tek renkli nesnelerde yön hâlâ belirsiz kalabilir. **Yapay zekâ destekli yüz hizalama** etiketi, tahminlerin yerleştirmede kullanıldığını gösterir.

Ollama erişilemezse geometrik eşleştirme devam eder. Modelin şeklini fotoğraflardaki sınırlar ve derinlik ölçümleri belirler. Sistem farklı çekim gruplarını birleştirir, eksik derinlikler için başka açılardan doğrulama arar. Stereo ölçüm başarısız olursa **Yaklaşık AI modeli** uyarısıyla yalnızca siluetlerden oluşturulmuş bir sonuç sunabilir. Bu çıktı iç girintileri güvenilir biçimde ölçmez.

Arka uç [COLMAP nesne maskeleri](https://colmap.github.io/faq.html#mask-image-regions) ile eşleştirme yapar. Döndürülmüş kareleri birleştirmek için SIFT eşleşmelerini ekler. Kamera konumlarını çözer, ekran kartında PatchMatch çalıştırır ve [derinlik haritalarını](https://colmap.github.io/format.html#depth-and-normal-maps) sınırlarla ortak bir hacimde birleştirir. Ayrı çekim grupları varsa yönleri, renkleri ve siluetleri karşılaştırır. Kamera konumları ve derinlikler oturum klasöründe saklanır. Yeni fotoğraf eklendiğinde hesaplama yenilenir.

Yüzey ayrıntısı için aynı bölgenin birden fazla açıdan görünmesi gerekir. Örtülü veya yansımalı bölgeler, tekrarlayan desenler ve düz renkli yüzeyler ölçüm hatasına yol açabilir. Üst ve alt yüz ayrı çekildiyse aralarında ortak yan yüzlerin bulunduğu geçiş kareleri çek. Algılanamayan yüzeyler yaklaşık tamamlanır. Geometrik doğruluk için bir referans ölçüsüyle kontrol et.

### Hızlı taslak

**Hızlı taslak** sekmesi, iki veya üç dik görünüşün siluetlerini kesiştirir. Üst görünüşte nesnenin önü aşağıya, yan görünüşte sağa baksın. İsteğe bağlı ön görünüşte taban altta olsun. Gerekirse kareleri seç veya döndür. Bu seçenek GPU gerektirmez ve yüzey derinliğini ölçmez.

Obje oturumunu tekrar açmak için masaüstündeki adresi `#` sonrasındaki kimlikle birlikte sakla. Docker taramaları `scan-data` biriminde, COLMAP model önbelleğini `colmap-cache` biriminde tutar. Docker dışında taramalar `backend/uploads` altında saklanır. Oturum bağlantısı fotoğraflara erişim sağlar.

## Güvenlik ve saklama

Uygulama ev veya okul ağı için tasarlandı. Tarama bağlantısını bilen herkes o taramanın fotoğraflarını görebilir. İnternete açacaksan HTTPS kullan ve bir erişim kodu belirle.

**Erişim kodu** için proje kökünde `.env` oluştur. Dosyaya `SCAN_ACCESS_CODE=` satırını ekle ve eşittirden sonra kendi uzun, rastgele kodunu yaz. Ayarları uygulamak için 4. adımdaki kendi Compose komutunu yeniden çalıştır. `.env` dosyasını Git'e ekleme.

`SCAN_PUBLIC_URL` ile bilgisayarda localhost üzerinden açılan uygulamanın QR kodunda kullanacağı tam adresi ayarlayabilirsin.

**Özel Ollama portu** kullanacaksan ayrı bir PowerShell'de `$env:OLLAMA_HOST='127.0.0.1:11435'; ollama serve` çalıştır. Docker için aşağıdaki satırları `.env` dosyasına ekleyip ilgili Compose komutunu yeniden çalıştır. Standart kurulumda bu satırlar gerekmez.

```dotenv
OCR_OLLAMA_URL=http://host.docker.internal:11435
SCAN_FACE_URL=http://host.docker.internal:11435
```

Windows başlatıcısı iki adresi de 11434'e ayarlar. Özel portta doğrudan Compose kullan. `OCR_MODEL` belge modelini değiştirir. 3D yön tahmininde yerel `qwen3.5:4b` kullanılır.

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

## Teknoloji seçimi

- **React + TypeScript + Vite:** küçük ve hızlı web arayüzü, mobil tarayıcı uyumu.
- **FastAPI + OpenCV:** görsel kabulü, belge perspektif düzeltme ve görüntü iyileştirme.
- **Tesseract OCR (tur+eng) + ReportLab** ile aranabilir PDF oluşturma.
- **python-docx:** OCR metnini düzenlenebilir Word belgesi olarak verme.
- **Docker Compose:** web ve API'yi tek komutla başlatma.
- **QR kod:** telefon tarayıcısını aynı tarama oturumuna bağlama.

## Docker olmadan geliştirme

Node.js 20, Python 3.12, Tesseract 5 ile Türkçe ve İngilizce dil verilerini kur. Proje kökünde aşağıdaki komutları çalıştır. Bu seçenek Docker kurulumundan bağımsızdır.

```powershell
python -m venv backend/.venv
.\backend\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
python backend/install_segmenter.py
npm ci
npm run dev
```

Terminaldeki **Local** adresini aç. Geliştirme modunda Vite arayüzü ve FastAPI birlikte başlar. API kontrol adresi `http://127.0.0.1:8000/api/health` olur. Yerel Ollama varsayılan olarak `127.0.0.1:11434` adresinde aranır. Ayrıntılı 3D için CUDA, ALIKED ve LightGlue destekli COLMAP gerekir. Gerekirse `SCAN_COLMAP` ortam değişkenine çalıştırılabilir dosyanın yolunu ata.

## Doğrulama

`.github/workflows/test.yml` her gönderimde sunucu testlerini Tesseract ile birlikte çalıştırır ve arayüzü derler.

Arayüzü ayrıca derlemek için Node.js 20 ile `npm ci` ve `npm run build` çalıştır. Çalışan Docker servislerinde PowerShell ile aşağıdaki kontrolleri çalıştırabilirsiniz. HTTP testi iki örnek oturum oluşturur, sentetik görselleri yükler ve Nginx üzerinden çıktıların içeriğini kontrol eder.

```powershell
docker compose exec -T backend python -m unittest discover
Get-Content -Raw -Encoding UTF8 scripts/check_api.py | docker compose exec -T backend python -
```

HTTP testi basılı metin tanımayı, kırpma ve sürüm çakışmalarını, metin düzenlemeyi, PDF, Word ve TXT çıktılarını, obje maskelerini ve hızlı STL üretimini kapsar. Fiziksel kamera ve ayrıntılı COLMAP işlemi ayrıca denenmelidir.

Hazır bir ayrıntılı modeli değiştirmeden kontrol etmek için son komutta `python -` sonrasına oturum kimliğini ekleyin. Bu seçenek fotoğraf sayısını, STL geometrisini, 125 mm ölçekli indirmeyi ve yüzey güven haritasını denetler.
