# Agentic-AI: Colab üzerinde Qwen gateway

Google Colab GPU'sunda Qwen modelini vLLM ile çalıştırır ve önüne OpenAI uyumlu bir gateway koyar. Gateway, ngrok üzerinden HTTPS ile dışarı açılır.

```
istemci ──HTTPS──> ngrok ──> gateway (127.0.0.1:8001) ──> vLLM (127.0.0.1:8000)
```

Gateway'in görevleri:
- API anahtarı ile kimlik doğrulama (kullanıcı başına ayrı anahtar)
- Kullanıcı başına dakikalık istek sınırı ve eşzamanlı istek sınırı
- Model düşünme (reasoning) içeriğinin istemciye hiç gitmemesi
- İzin verilen istek alanlarıyla sınırlı doğrulama; uzak görsel URL'leri varsayılan olarak kapalı

## Dosyalar

| Dosya | İçerik |
|---|---|
| `launcher.py` | Ayarlar, vLLM ve gateway başlatma, uçtan uca testler, ngrok tüneli |
| `gateway/proxy.py` | FastAPI gateway |
| `colab_cell.py` | Colab'a yapıştırılacak hücre: depoyu çeker ve `launcher.py`'yi çalıştırır |

## Kurulum

1. Colab'da yaklaşık 80 GB VRAM'li bir GPU seçin (A100 80GB veya H100). Model BF16'da 128K bağlamla çalışıyor.
2. Colab'ın sol menüsündeki **Secrets** bölümüne şunları ekleyin ve notebook erişimini açın:
   - `VLLM_API_KEY`: istemcilerin kullanacağı anahtar (en az 16 karakter, rastgele)
   - `NGROK_TOKEN`: ngrok authtoken
   - İsteğe bağlı `EXTRA_API_KEYS_JSON`: ek kullanıcılar, örneğin `{"ali": "uzun-rastgele-anahtar"}`
3. `colab_cell.py` dosyasının içeriğini bir hücreye yapıştırıp çalıştırın.

Hücre önce testleri çalıştırır: normal cevap, streaming, tool calling ve görsel. Hepsi geçerse ngrok tünelini açar ve bağlantı bilgilerini yazdırır. Herhangi bir adım başarısız olursa dış erişim kapatılır.

## İstemci ayarları

- **Provider:** OpenAI Compatible
- **Base URL:** hücre çıktısındaki `https://....ngrok-free.app/v1`
- **Model:** `qwen3.8-27b`
- **API Key:** `VLLM_API_KEY` değeri

Kullanım istatistiği: `GET /v1/gateway/usage`. Sayaçlar bellekte tutulur ve yeniden başlatmada sıfırlanır.

## Ayarlar

Ayarlar `launcher.py` dosyasının başında, `AYARLAR` bloğundadır. Önemli olanlar:
- `DEFAULT_OUTPUT_TOKENS` ve `MAX_OUTPUT_TOKENS`: düşünme tokenları da bu sınıra dahildir. Değer düşük tutulursa model düşünürken sınır dolar ve cevap boş döner.
- `MAX_INFLIGHT`: aynı anda işlenen istek sayısı; aşılırsa `429` döner.
- `ALLOW_REMOTE_MEDIA`: yalnızca güvendiğiniz kullanıcılar varsa açın (SSRF riski).

## Sürüm sabitleme

`colab_cell.py` varsayılan olarak `main` dalının son halini çeker. Çalışan bir sürümü sabitlemek için bir etiket oluşturun (`git tag v1.0.0 && git push --tags`) ve hücrede `REF = 'v1.0.0'` yazın.
