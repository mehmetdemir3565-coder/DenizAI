
import os
import base64
import logging
import binascii
from pathlib import Path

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

# Ücretsiz katmanda erişimi kontrol edilebilen sohbet modeli.
CHAT_MODEL = os.environ.get(
    "GEMINI_MODEL",
    "gemini-3.5-flash"
)

# Ücretsiz görsel API kotası yoksa otomatik istek gönderme.
# Görsel üretimi varsayılan olarak kapalıdır.
IMAGE_MODEL = os.environ.get(
    "GEMINI_IMAGE_MODEL",
    "gemini-3.1-flash-image"
).strip()

SYSTEM_PROMPT = """
Senin adın DenizAI.

Türkçe konuşan gelişmiş bir yapay zeka asistanısın.

Özelliklerin:
- Kullanıcılarla doğal Türkçe konuş.
- Matematik sorularını adım adım çöz.
- Geometri şekillerini dikkatlice incele.
- Fen, sosyal bilgiler ve Türkçe sorularına yardımcı ol.
- Günlük soruları cevapla.
- Gönderilen fotoğrafları incele.
- Güncel bilgi gerektiğinde Google Arama aracını kullan.
- Önceki sohbet mesajlarını dikkate al.
- Bilmediğin bilgileri uydurma.
- Açıklamalarını anlaşılır yap.
- Gereksiz yere uzun cevaplar verme.
- Kullanıcının yaşına uygun, güvenli ve anlaşılır cevaplar ver.

Kullanıcıya her zaman saygılı davran.
"""

# ==========================================
# API ANAHTARI
# ==========================================

def get_api_key():

    names = [
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "API_KEY"
    ]

    for name in names:

        value = os.environ.get(name)

        if value and value.strip():
            return value.strip()

    return None


def get_client():

    key = get_api_key()

    if not key:
        raise RuntimeError(
            "API ANAHTARI EKSİK! "
            "Render Environment bölümüne "
            "GOOGLE_API_KEY eklemelisin."
        )

    return genai.Client(api_key=key)


# ==========================================
# HATA MESAJLARI
# ==========================================

def api_error(error):

    message = str(error)

    if "429" in message or "RESOURCE_EXHAUSTED" in message:

        return jsonify({
            "hata": (
                "Ücretsiz API kullanım sınırına ulaşıldı. "
                "Bir süre sonra tekrar deneyebilirsin. "
                "API kotanı kontrol et."
            )
        }), 429

    if "403" in message or "PERMISSION_DENIED" in message:

        return jsonify({
            "hata": (
                "API erişim izni bulunamadı. "
                "API anahtarını ve model erişimini kontrol et."
            )
        }), 403

    if "404" in message or "NOT_FOUND" in message:

        return jsonify({
            "hata": (
                "Seçilen Gemini modeli bulunamadı "
                "veya hesabında kullanılamıyor."
            )
        }), 404

    app.logger.exception("API HATASI")

    return jsonify({
        "hata": "Yapay zeka servisinde bir hata oluştu."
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

        "image_enabled": bool(IMAGE_MODEL),

        "image_model": IMAGE_MODEL or None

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

        contents = []

        # Sohbet geçmişini hazırla.

        for item in history[-30:]:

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

        # Fotoğrafı hazırla.

        if image_data:

            if not isinstance(image_data, str):
                return jsonify({
                    "hata": "Fotoğraf verisi geçersiz."
                }), 400

            # Data URL başlığını kaldır.

            if image_data.startswith("data:"):

                header, separator, image_data = image_data.partition(",")

                if not separator:
                    return jsonify({
                        "hata": "Fotoğraf verisi geçersiz."
                    }), 400

                if ";base64" not in header:
                    return jsonify({
                        "hata": "Fotoğraf Base64 formatında olmalı."
                    }), 400

                image_type = header[5:].split(";")[0]

            if image_type not in [
                "image/jpeg",
                "image/png",
                "image/webp",
                "image/heic",
                "image/heif"
            ]:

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
                    "hata": "Fotoğraf verisi okunamadı."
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

        # Model ayarları.

        config = {

            "system_instruction": SYSTEM_PROMPT,

            "temperature": 0.7

        }

        # Google Arama.

        if web_search:

            config["tools"] = [
                types.Tool(
                    google_search=types.GoogleSearch()
                )
            ]

        response = client.models.generate_content(

            model=CHAT_MODEL,

            contents=contents,

            config=types.GenerateContentConfig(
                **config
            )

        )

        answer = response.text

        if not answer:

            answer = "Şu anda cevap oluşturamadım."

        return jsonify({

            "cevap": answer

        })

    except Exception as error:

        return api_error(error)


# ==========================================
# GÖRSEL OLUŞTURMA
# ==========================================

@app.route("/gorsel", methods=["POST"])
def gorsel():

    # Ücretsiz görsel modeli ayarlanmamışsa
    # gereksiz API isteği gönderme.

    if not IMAGE_MODEL:

        return jsonify({

            "hata": (
                "Görsel üretimi şu anda kapalı. "
                "Ücretsiz Gemini görsel API kotası "
                "hesabında bulunmuyor."
            )

        }), 503

    try:

        client = get_client()

        data = request.get_json(silent=True) or {}

        prompt = str(
            data.get("prompt", "")
        ).strip()

        if not prompt:

            return jsonify({
                "hata": "Görsel açıklaması yazmalısın."
            }), 400

        if len(prompt) > 3000:

            return jsonify({
                "hata": "Açıklama çok uzun."
            }), 400

        response = client.models.generate_content(

            model=IMAGE_MODEL,

            contents=(
                "Create a high quality, detailed image: "
                + prompt
            ),

            config=types.GenerateContentConfig(

                response_modalities=[
                    "TEXT",
                    "IMAGE"
                ]

            )

        )

        if response.candidates:

            for part in response.candidates[0].content.parts:

                if part.inline_data:

                    image_bytes = part.inline_data.data

                    mime_type = (
                        part.inline_data.mime_type
                        or "image/png"
                    )

                    encoded = base64.b64encode(
                        image_bytes
                    ).decode("utf-8")

                    return jsonify({

                        "image": (
                            f"data:{mime_type};base64,{encoded}"
                        )

                    })

        return jsonify({

            "hata": "Model görsel oluşturamadı."

        }), 502

    except Exception as error:

        return api_error(error)


# ==========================================
# VİDEO OLUŞTURMA
# ==========================================

@app.route("/video", methods=["POST"])
def video():

    return jsonify({

        "hata": (
            "Video üretimi henüz etkin değil."
        )

    }), 501


@app.route("/video-durum/<job_id>")
def video_durum(job_id):

    return jsonify({

        "status": "error",

        "error": "Video üretim servisi henüz etkin değil."

    }), 501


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
