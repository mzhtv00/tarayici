# BiRefNet Lite 512

Kaydedilen 3D fotoğraflar için [BiRefNet Lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite) modelinin [Studio Ludens ONNX sürümü](https://huggingface.co/studioludens/birefnet-lite-512/tree/962e67969ec6acec9c19fab76acee4f5e22e990c) kullanılır. [MIT lisansı](BiRefNet-LICENSE.txt) bu klasördedir. Docker oluşturulurken yaklaşık 192 MB indirilir ve SHA-256 özeti doğrulanır. Model dosyası Git'e eklenmez. Uygulama çalışırken model indirmez veya fotoğrafları bir çıkarım servisine göndermez.

Docker dışında kurulum için proje kökünde Python 3.11 veya üstüyle `python backend/install_segmenter.py` çalıştır. Model bulunmazsa veya yüklenemezse hızlı algılayıcı kullanılır. `SCAN_SEGMENTER=u2netp` ile yalnızca hızlı algılayıcıyı kullanabilirsin.

# U²-Net küçük model

Bu klasördeki `u2netp.onnx`, [U²-Net](https://github.com/xuebinqin/U-2-Net) modelinin
[rembg tarafından dağıtılan ONNX dosyasıdır](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx).
Lisansı [Apache 2.0](U-2-Net-LICENSE.txt). Ağırlıklar değiştirilmedi.

SHA256 `309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8`
