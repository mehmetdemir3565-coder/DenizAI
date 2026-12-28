
import os
import base64
import logging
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

CHAT_MODEL = os.environ.get(
    "GEMINI_MODEL",
    "gemini-3.5-flash"
)

IMAGE_MODEL = os.environ.get(
    "GEMINI_IMAGE_MODEL",
    "gemini-3.1-flash-lite-image"
)

SYSTEM_PROMPT = """
Senin adın DenizAI.

Türkçe konuşan gelişmiş bir yapay zeka asistanısın.

Özelliklerin:
- Kullanıcılarla doğal Türkçe konuş.
- Matematik sorularını adım adım çöz.
- Geometri şekillerini dikkatlice incele.
- Fen, sosyal bilgiler ve Türkçe sorularına yardımcı ol.
- Günlük soruları cevapla.
- Fotoğrafları incele.
- Güncel bilgi gerektiğinde Google Arama aracını kullan.
- Önceki sohbet mesajlarını dikkate al.
- Bilmediğin bilgileri uydurma.
- Açıklamalarını anlaşılır yap.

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

        "image_model": IMAGE_MODEL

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

        # Fotoğrafı son kullanıcı mesajına ekle.

        if image_data:

            image_bytes = base64.b64decode(
                image_data,
                validate=True
            )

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

        # Google Arama ile güncel araştırma.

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

        app.logger.exception("SOHBET HATASI")

        return jsonify({

            "hata": str(error)

        }), 500


# ==========================================
# GÖRSEL OLUŞTURMA
# ==========================================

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
                "hata": "Açıklama çok uzun."
            }), 400

        # Gemini görsel üretimi.
        # Developer API için generate_content kullanılır.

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

        # Gelen cevaptaki görseli bul.

        if not response.candidates:

            return jsonify({
                "hata": "Modelden cevap alınamadı."
            }), 500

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

            "hata": (
                "Model görsel üretmedi. "
                "Model erişimini ve API kullanım kotasını kontrol et."
            )

        }), 500

    except Exception as error:

        app.logger.exception("GÖRSEL ÜRETME HATASI")

        return jsonify({

            "hata": str(error)

        }), 500


# ==========================================
# VİDEO OLUŞTURMA
# ==========================================

@app.route("/video", methods=["POST"])
def video():

    return jsonify({

        "hata": (
            "Video üretimi henüz etkin değil. "
            "Video modeli için ayrıca API entegrasyonu gerekiyor."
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
