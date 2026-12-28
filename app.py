import os
import base64
import binascii
import logging
from pathlib import Path

import requests

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from google import genai
from google.genai import types


# ==========================================
# DENIZAI - ANA AYARLAR
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__, static_folder=None)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

logging.basicConfig(level=logging.INFO)

CHAT_MODEL = os.environ.get(
    "GEMINI_MODEL",
    "gemini-3.5-flash"
)

CLOUDFLARE_IMAGE_MODEL = (
    "@cf/black-forest-labs/flux-1-schnell"
)

CLOUDFLARE_URL = (
    "https://api.cloudflare.com/client/v4/"
    "accounts/{account_id}/ai/run/"
    + CLOUDFLARE_IMAGE_MODEL
)

SYSTEM_PROMPT = """
Senin adın DenizAI.

Türkçe konuşan gelişmiş bir yapay zekâ asistanısın.

Özelliklerin:
- Doğal Türkçe konuş.
- Matematik sorularını adım adım çöz.
- Fen, sosyal bilgiler ve Türkçe konularına yardımcı ol.
- Günlük soruları cevapla.
- Fotoğrafları incele.
- Güncel bilgi gerektiğinde Google Arama aracını kullan.
- Sohbet geçmişini dikkate al.
- Bilmediğin bilgileri uydurma.
- Açıklamalarını anlaşılır yap.
- Güvenli ve yaşa uygun cevaplar ver.
"""


# ==========================================
# GOOGLE API
# ==========================================

def get_api_key():
    for name in (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "API_KEY"
    ):
        value = os.environ.get(name)

        if value and value.strip():
            return value.strip()

    return None


def get_client():
    key = get_api_key()

    if not key:
        raise RuntimeError(
            "Google API anahtarı bulunamadı."
        )

    return genai.Client(api_key=key)


# ==========================================
# CLOUDFLARE
# ==========================================

def get_cloudflare_settings():
    account_id = os.environ.get(
        "CLOUDFLARE_ACCOUNT_ID", ""
    ).strip()

    api_token = os.environ.get(
        "CLOUDFLARE_API_TOKEN", ""
    ).strip()

    if not account_id or not api_token:
        raise RuntimeError(
            "Cloudflare Account ID veya API Token eksik."
        )

    return account_id, api_token


# ==========================================
# GÖRSEL İSTEMİNİ İNGİLİZCEYE ÇEVİR
# ==========================================

def prepare_image_prompt(user_prompt):
    try:
        client = get_client()

        instruction = f"""
Translate this image request into clear English.

Preserve the exact subject, objects, colors,
actions and setting requested by the user.

Do not replace the main subject.
Do not add unrelated objects or people.

Return only the English image prompt.

User request:
{user_prompt}
"""

        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=instruction,
            config=types.GenerateContentConfig(
                temperature=0.1
            )
        )

        translated = (response.text or "").strip()

        if translated:
            return translated

    except Exception:
        app.logger.exception(
            "Görsel istemi çevrilemedi."
        )

    return user_prompt


# ==========================================
# VİDEO İSTEMİNİ İNGİLİZCEYE ÇEVİR
# ==========================================

def prepare_video_prompt(user_prompt):
    try:
        client = get_client()

        instruction = f"""
Translate this video description into clear English.

Preserve:
- The exact subject and objects.
- All actions and movements.
- The environment and colors.
- Camera movements and visual style.
- The sequence of events.

Do not add unrelated details.
Return only the English video prompt.

User request:
{user_prompt}
"""

        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=instruction,
            config=types.GenerateContentConfig(
                temperature=0.1
            )
        )

        translated = (response.text or "").strip()

        if translated:
            return translated, True

    except Exception:
        app.logger.exception(
            "Video istemi çevrilemedi."
        )

    # Çeviri başarısız olursa Türkçe metinle devam et.
    return user_prompt, False


# ==========================================
# HATA YÖNETİMİ
# ==========================================

def api_error(error, service="AI"):
    message = str(error)

    app.logger.error(
        "%s API HATASI: %s",
        service,
        message[:1500]
    )

    if (
        "429" in message
        or "RESOURCE_EXHAUSTED" in message
    ):
        return jsonify({
            "hata": (
                "Ücretsiz kullanım sınırına ulaşıldı. "
                "Bir süre sonra tekrar deneyebilirsin."
            )
        }), 429

    if (
        "503" in message
        or "UNAVAILABLE" in message
    ):
        return jsonify({
            "hata": (
                "Yapay zekâ servisi şu anda yoğun. "
                "Biraz sonra tekrar dene."
            )
        }), 503

    if (
        "403" in message
        or "PERMISSION_DENIED" in message
    ):
        return jsonify({
            "hata": "API erişim izni bulunamadı."
        }), 403

    if (
        "404" in message
        or "NOT_FOUND" in message
    ):
        return jsonify({
            "hata": "Model bulunamadı veya erişime açık değil."
        }), 404

    return jsonify({
        "hata": service + " servisinde bir hata oluştu."
    }), 500


# ==========================================
# ANA SAYFA
# ==========================================

@app.route("/")
def index():
    return send_from_directory(
        BASE_DIR,
        "index.html"
    )


# ==========================================
# SUNUCU DURUMU
# ==========================================

@app.route("/health")
def health():
    return jsonify({
        "ok": True,
        "api_key_configured": bool(get_api_key()),
        "chat_model": CHAT_MODEL,

        "image_enabled": bool(
            os.environ.get("CLOUDFLARE_ACCOUNT_ID")
            and os.environ.get("CLOUDFLARE_API_TOKEN")
        ),

        "image_provider": "Cloudflare Workers AI",
        "image_model": CLOUDFLARE_IMAGE_MODEL,

        "animation_enabled": True,
        "video_translation_enabled": True,
        "ai_video_enabled": False,

        "ai_video_message": (
            "Ücretsiz gerçek AI video sağlayıcısı henüz yapılandırılmadı."
        )
    })


# ==========================================
# YAPAY ZEKA SOHBETİ
# ==========================================

@app.route("/sor", methods=["POST"])
def sor():
    try:
        client = get_client()

        data = request.get_json(silent=True) or {}

        history = data.get("gecmis", [])
        image_data = data.get("resim")
        image_type = data.get(
            "resim_turu",
            "image/jpeg"
        )

        web_search = bool(
            data.get("web_search", False)
        )

        if not isinstance(history, list):
            return jsonify({
                "hata": "Sohbet geçmişi geçersiz."
            }), 400

        contents = []

        for item in history[-30:]:
            if not isinstance(item, dict):
                continue

            role = (
                "user"
                if item.get("rol") == "user"
                else "model"
            )

            message = str(
                item.get("metin", "")
            )[:12000]

            if message:
                contents.append(
                    types.Content(
                        role=role,
                        parts=[
                            types.Part.from_text(
                                text=message
                            )
                        ]
                    )
                )

        # Fotoğraf kontrolü
        if image_data:
            if not isinstance(image_data, str):
                return jsonify({
                    "hata": "Fotoğraf verisi geçersiz."
                }), 400

            if image_data.startswith("data:"):
                header, separator, image_data = (
                    image_data.partition(",")
                )

                if not separator or ";base64" not in header:
                    return jsonify({
                        "hata": "Fotoğraf formatı geçersiz."
                    }), 400

                image_type = header[5:].split(";")[0]

            allowed_types = [
                "image/jpeg",
                "image/png",
                "image/webp",
                "image/heic",
                "image/heif"
            ]

            if image_type not in allowed_types:
                return jsonify({
                    "hata": "Desteklenmeyen fotoğraf formatı."
                }), 400

            try:
                image_bytes = base64.b64decode(
                    image_data,
                    validate=True
                )
            except (ValueError, binascii.Error):
                return jsonify({
                    "hata": "Fotoğraf okunamadı."
                }), 400

            if len(image_bytes) > 8 * 1024 * 1024:
                return jsonify({
                    "hata": "Fotoğraf en fazla 8 MB olabilir."
                }), 413

            image_part = types.Part.from_bytes(
                data=image_bytes,
                mime_type=image_type
            )

            last_user = None

            for content in reversed(contents):
                if content.role == "user":
                    last_user = content
                    break

            if last_user:
                last_user.parts.append(image_part)
            else:
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            image_part,
                            types.Part.from_text(
                                text="Bu fotoğrafı incele."
                            )
                        ]
                    )
                )

        if not contents:
            return jsonify({
                "hata": "Bir mesaj yazmalısın."
            }), 400

        config = {
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.7
        }

        if web_search:
            config["tools"] = [
                types.Tool(
                    google_search=types.GoogleSearch()
                )
            ]

        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(**config)
        )

        answer = response.text or (
            "Şu anda cevap oluşturamadım."
        )

        return jsonify({
            "cevap": answer
        })

    except Exception as error:
        return api_error(error, "Gemini")


# ==========================================
# GÖRSEL OLUŞTURMA
# ==========================================

@app.route("/gorsel", methods=["POST"])
def gorsel():
    try:
        account_id, api_token = get_cloudflare_settings()

        data = request.get_json(silent=True) or {}

        prompt = str(
            data.get("prompt", "")
        ).strip()

        if not prompt:
            return jsonify({
                "hata": "Görsel açıklaması yazmalısın."
            }), 400

        if len(prompt) > 2048:
            return jsonify({
                "hata": "Görsel açıklaması en fazla 2048 karakter olabilir."
            }), 400

        final_prompt = prepare_image_prompt(prompt)

        url = CLOUDFLARE_URL.format(
            account_id=account_id
        )

        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json"
            },
            json={
                "prompt": final_prompt,
                "steps": 4
            },
            timeout=(15, 180)
        )

        if response.status_code == 429:
            return jsonify({
                "hata": (
                    "Cloudflare ücretsiz kullanım sınırına ulaşıldı."
                )
            }), 429

        if response.status_code in (401, 403):
            return jsonify({
                "hata": (
                    "Cloudflare API Token geçersiz "
                    "veya gerekli izne sahip değil."
                )
            }), response.status_code

        if not response.ok:
            app.logger.error(
                "Cloudflare hatası: %s",
                response.text[:1000]
            )

            return jsonify({
                "hata": "Cloudflare görsel servisi hata verdi."
            }), 502

        result = response.json()

        if result.get("success") is False:
            return jsonify({
                "hata": "Görsel modeli isteği tamamlayamadı."
            }), 502

        image_base64 = (
            result.get("result", {}).get("image")
        )

        if not image_base64:
            return jsonify({
                "hata": "Model görsel oluşturamadı."
            }), 502

        try:
            image_bytes = base64.b64decode(
                image_base64,
                validate=True
            )
        except (ValueError, binascii.Error):
            return jsonify({
                "hata": "Oluşturulan görsel okunamadı."
            }), 502

        if len(image_bytes) > 8 * 1024 * 1024:
            return jsonify({
                "hata": "Oluşturulan görsel çok büyük."
            }), 502

        encoded_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        return jsonify({
            "image": (
                "data:image/jpeg;base64,"
                + encoded_image
            ),
            "model": CLOUDFLARE_IMAGE_MODEL
        })

    except requests.exceptions.Timeout:
        return jsonify({
            "hata": "Görsel oluşturma zaman aşımına uğradı."
        }), 504

    except requests.exceptions.RequestException:
        app.logger.exception(
            "Cloudflare bağlantı hatası"
        )

        return jsonify({
            "hata": "Cloudflare sunucusuna bağlanılamadı."
        }), 502

    except Exception as error:
        return api_error(error, "Cloudflare")


# ==========================================
# VİDEO AÇIKLAMASINI İNGİLİZCEYE ÇEVİR
# ==========================================

@app.route("/video-cevir", methods=["POST"])
def video_cevir():
    data = request.get_json(silent=True) or {}

    prompt = str(
        data.get("prompt", "")
    ).strip()

    if not prompt:
        return jsonify({
            "hata": "Video açıklaması yazmalısın."
        }), 400

    if len(prompt) > 2048:
        return jsonify({
            "hata": "Video açıklaması en fazla 2048 karakter olabilir."
        }), 400

    translated, success = prepare_video_prompt(prompt)

    return jsonify({
        "prompt": translated,
        "translated": success,
        "warning": (
            ""
            if success
            else "Çeviri yapılamadı. Türkçe açıklamayla devam ediliyor."
        )
    })


# ==========================================
# GERÇEK AI VİDEO
# ==========================================

@app.route("/video", methods=["POST"])
def video():
    return jsonify({
        "status": "unavailable",
        "hata": (
            "Ücretsiz gerçek AI video servisi henüz "
            "yapılandırılmadı. Ücretli servise geçiş yapılmadı. "
            "Ücretsiz animasyon sistemini kullanabilirsin."
        )
    }), 503


@app.route("/video-durum/<job_id>")
def video_durum(job_id):
    return jsonify({
        "status": "unavailable",
        "error": "Gerçek AI video servisi etkin değil."
    }), 503


# ==========================================
# HATA YÖNETİMİ
# ==========================================

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "hata": "Dosya boyutu çok büyük."
    }), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "hata": "Sayfa bulunamadı."
    }), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({
        "hata": "Sunucuda beklenmeyen bir hata oluştu."
    }), 500


# ==========================================
# SUNUCUYU BAŞLAT
# ==========================================

if __name__ == "__main__":
    port = int(
        os.environ.get("PORT", 5000)
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
