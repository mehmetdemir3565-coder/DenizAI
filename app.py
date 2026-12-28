
import os
import base64
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from google import genai
from google.genai import types

# --------------------------------------------------
# DENIZAI - FLASK SUNUCUSU
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__, static_folder=None)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

CHAT_MODEL = os.environ.get(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

IMAGE_MODEL = os.environ.get(
    "GEMINI_IMAGE_MODEL",
    "imagen-4.0-generate-001"
)

SYSTEM_PROMPT = """
Senin adın DenizAI.

Sen Türkçe konuşan gelişmiş bir yapay zeka asistanısın.

Özelliklerin:
- Kullanıcılarla doğal ve akıcı Türkçe konuş.
- Matematik sorularını adım adım çöz.
- Geometri şekillerini dikkatlice incele.
- Fen, sosyal bilgiler ve Türkçe sorularına yardımcı ol.
- Günlük yaşam sorularını cevapla.
- Kullanıcının gönderdiği fotoğrafları analiz et.
- Güncel bilgi gerektiğinde Google Arama aracını kullan.
- Emin olmadığın bilgileri kesinmiş gibi anlatma.
- Önceki sohbet mesajlarını dikkate al.

Cevapların anlaşılır, düzenli ve yardımcı olsun.
"""

# --------------------------------------------------
# API ANAHTARI
# --------------------------------------------------

def get_api_key():

    # Render ortam değişkenlerini kontrol et.
    possible_names = [
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "API_KEY"
    ]

    for name in possible_names:

        value = os.environ.get(name)

        if value and value.strip():

            return value.strip(), name

    return None, None


def get_client():

    api_key, source = get_api_key()

    if not api_key:

        raise RuntimeError(
            "API ANAHTARI BULUNAMADI! "
            "Render Environment bölümüne "
            "GOOGLE_API_KEY veya GEMINI_API_KEY eklemelisin."
        )

    return genai.Client(api_key=api_key)


# --------------------------------------------------
# ANA SAYFA
# --------------------------------------------------

@app.route("/")
def index():

    return send_from_directory(
        BASE_DIR,
        "index.html"
    )


# --------------------------------------------------
# SUNUCU KONTROLÜ
# --------------------------------------------------

@app.route("/health")
def health():

    api_key, source = get_api_key()

    return jsonify({

        "ok": True,

        "api_key_configured": bool(api_key),

        "api_key_source": source if source else None,

        "chat_model": CHAT_MODEL,

        "image_model": IMAGE_MODEL

    })


# --------------------------------------------------
# YAPAY ZEKA SOHBETİ
# --------------------------------------------------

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

        # Fotoğrafı ekle.

        if image_data:

            image_bytes = base64.b64decode(
                image_data,
                validate=True
            )

            if len(image_bytes) > 8 * 1024 * 1024:

                return jsonify({
                    "hata": "Fotoğraf en fazla 8 MB olabilir."
                }), 413

            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_bytes(
                            data=image_bytes,
                            mime_type=image_type
                        ),
                        types.Part.from_text(
                            text="Bu fotoğrafı dikkatlice incele ve kullanıcının sorusunu cevapla."
                        )
                    ]
                )
            )

        if not contents:

            return jsonify({
                "hata": "Lütfen bir mesaj yaz."
            }), 400

        # Yapay zeka ayarları.

        config_options = {

            "system_instruction": SYSTEM_PROMPT,

            "temperature": 0.7

        }

        # Güncel haber ve internet araştırması.

        if web_search:

            config_options["tools"] = [
                types.Tool(
                    google_search=types.GoogleSearch()
                )
            ]

        response = client.models.generate_content(

            model=CHAT_MODEL,

            contents=contents,

            config=types.GenerateContentConfig(
                **config_options
            )

        )

        answer = response.text

        if not answer:

            answer = "Şu anda bir cevap oluşturamadım. Tekrar deneyebilir misin?"

        return jsonify({

            "cevap": answer

        })

    except Exception as error:

        app.logger.exception("Sohbet hatası")

        return jsonify({

            "hata": str(error)

        }), 500


# --------------------------------------------------
# GÖRSEL OLUŞTURMA
# --------------------------------------------------

@app.route("/gorsel", methods=["POST"])
def gorsel():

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
                "hata": "Açıklama en fazla 3000 karakter olabilir."
            }), 400

        result = client.models.generate_images(

            model=IMAGE_MODEL,

            prompt=prompt,

            config=types.GenerateImagesConfig(

                number_of_images=1,

                aspect_ratio="1:1"

            )

        )

        if not result.generated_images:

            return jsonify({
                "hata": "Görsel oluşturulamadı."
            }), 500

        image_bytes = (
            result.generated_images[0]
            .image.image_bytes
        )

        encoded_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        return jsonify({

            "image": (
                "data:image/png;base64,"
                + encoded_image
            )

        })

    except Exception as error:

        app.logger.exception("Görsel oluşturma hatası")

        return jsonify({

            "hata": str(error)

        }), 500


# --------------------------------------------------
# VİDEO OLUŞTURMA
# --------------------------------------------------

@app.route("/video", methods=["POST"])
def video():

    return jsonify({

        "hata": (
            "Video üretimi için yeni video API entegrasyonu gerekiyor. "
            "Eski Veo API uç noktaları artık kullanılamıyor."
        )

    }), 501


@app.route("/video-durum/<job_id>")
def video_durum(job_id):

    return jsonify({

        "hata": "Video üretim servisi henüz etkin değil."

    }), 501


# --------------------------------------------------
# HATA YÖNETİMİ
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "hata": "Gönderilen dosya çok büyük."

    }), 413


@app.errorhandler(404)
def not_found(error):

    return jsonify({

        "hata": "İstenen sayfa bulunamadı."

    }), 404


# --------------------------------------------------
# SUNUCUYU BAŞLAT
# --------------------------------------------------

if __name__ == "__main__":

    port = int(
        os.environ.get("PORT", 5000)
    )

    app.run(

        host="0.0.0.0",

        port=port,

        debug=False

    )
