
import os
import uuid
import base64
import logging
import requests

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

from google import genai
from google.genai import types


# -----------------------------
# UYGULAMA AYARLARI
# -----------------------------

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

logging.basicConfig(level=logging.INFO)

GOOGLE_API_KEY = (
    os.environ.get("GOOGLE_API_KEY")
    or os.environ.get("GEMINI_API_KEY")
    or os.environ.get("API_KEY")
)

CLOUDFLARE_ACCOUNT_ID = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
CLOUDFLARE_API_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN")

CHAT_MODEL = os.environ.get(
    "GEMINI_MODEL",
    "gemini-3.1-flash-lite"
)

IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"

client = None

if GOOGLE_API_KEY:
    client = genai.Client(api_key=GOOGLE_API_KEY)


# -----------------------------
# ANA SAYFA
# -----------------------------

@app.route("/")
def home():
    return send_file("index.html")


# -----------------------------
# SAĞLIK KONTROLÜ
# -----------------------------

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "chat_ready": client is not None,
        "image_ready": bool(
            CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN
        )
    })


# -----------------------------
# SOHBET
# -----------------------------

@app.route("/sor", methods=["POST"])
def sor():
    try:
        if client is None:
            return jsonify({
                "error": "Google API anahtarı ayarlanmamış."
            }), 500

        data = request.get_json(silent=True) or {}

        mesaj = data.get("mesaj", "")
        gecmis = data.get("gecmis", [])
        google_search = data.get("google_search", False)

        if not mesaj and not data.get("image"):
            return jsonify({"error": "Mesaj boş olamaz."}), 400

        contents = []

        for item in gecmis:
            role = item.get("role", "user")
            text = item.get("text", "")

            if text:
                contents.append({
                    "role": role,
                    "parts": [{"text": text}]
                })

        user_parts = []

        if mesaj:
            user_parts.append({"text": mesaj})

        image_data = data.get("image")

        if image_data:
            try:
                if "," in image_data:
                    image_data = image_data.split(",", 1)[1]

                image_bytes = base64.b64decode(image_data)

                user_parts.append({
                    "inline_data": {
                        "mime_type": data.get(
                            "image_mime",
                            "image/jpeg"
                        ),
                        "data": image_bytes
                    }
                })

            except Exception:
                return jsonify({
                    "error": "Görsel okunamadı."
                }), 400

        contents.append({
            "role": "user",
            "parts": user_parts
        })

        config = types.GenerateContentConfig(
            temperature=0.7
        )

        if google_search:
            config.tools = [
                types.Tool(
                    google_search=types.GoogleSearch()
                )
            ]

        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=contents,
            config=config
        )

        return jsonify({
            "cevap": response.text or "Yanıt oluşturulamadı."
        })

    except Exception as e:
        logging.exception("Sohbet hatası")

        return jsonify({
            "error": str(e)
        }), 500


# -----------------------------
# GÖRSEL PROMPTUNU DÜZENLE
# -----------------------------

def prepare_image_prompt(user_prompt):

    if not client:
        return (
            user_prompt
            + ". Show the complete subject, wide shot, "
              "fully visible, uncropped."
        )

    instruction = f"""
Translate the following image request into a clear,
detailed English image-generation prompt.

IMPORTANT RULES:

1. Preserve the exact main subject requested by the user.
2. Never replace the subject with a different object or person.
3. Do not add unrelated subjects.
4. Show the ENTIRE requested object.
5. Use a wide camera shot, not a close-up.
6. Keep the complete subject inside the image boundaries.
7. Do not crop, cut off, zoom into or partially hide the subject.
8. Leave empty space around the subject.
9. Center the complete subject in the composition.

SPECIAL RULE FOR CARS:
If the user requests a car, show the complete car.
Include the front bumper, rear bumper, all wheels,
windows, roof and entire body.
The car must fit completely inside the image.
Use a wide three-quarter view or full side view.
Do not show only the right or left part of the car.

User request:
{user_prompt}

Return only the final English image prompt.
"""

    try:
        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=instruction
        )

        translated_prompt = (response.text or "").strip()

        if not translated_prompt:
            translated_prompt = user_prompt

        return (
            translated_prompt
            + ". Wide shot, complete subject fully visible, "
              "entire object inside frame, uncropped composition, "
              "camera pulled back, centered subject, "
              "generous empty space around the subject, "
              "no close-up, no partial object, no cut-off edges."
        )

    except Exception:
        logging.exception("Görsel prompt düzenleme hatası")

        return (
            user_prompt
            + ". Show the entire subject, wide shot, "
              "fully visible, uncropped, camera pulled back, "
              "centered, with empty space around the subject."
        )


# -----------------------------
# GÖRSEL OLUŞTURMA
# -----------------------------

@app.route("/gorsel", methods=["POST"])
def gorsel():

    try:
        if not CLOUDFLARE_ACCOUNT_ID or not CLOUDFLARE_API_TOKEN:
            return jsonify({
                "error": "Cloudflare API ayarları eksik."
            }), 500

        data = request.get_json(silent=True) or {}

        prompt = data.get("prompt", "").strip()

        if not prompt:
            return jsonify({
                "error": "Lütfen bir görsel açıklaması yaz."
            }), 400

        final_prompt = prepare_image_prompt(prompt)

        url = (
            "https://api.cloudflare.com/client/v4/accounts/"
            + CLOUDFLARE_ACCOUNT_ID
            + "/ai/run/"
            + IMAGE_MODEL
        )

        headers = {
            "Authorization": "Bearer " + CLOUDFLARE_API_TOKEN,
            "Content-Type": "application/json"
        }

        payload = {
            "prompt": final_prompt
        }

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=180
        )

        if response.status_code != 200:
            logging.error("Cloudflare hatası: %s", response.text)

            return jsonify({
                "error": "Görsel oluşturulamadı: "
                         + response.text[:1000]
            }), 500

        result = response.json()

        if not result.get("success"):
            return jsonify({
                "error": "Cloudflare görsel oluşturma işlemi başarısız."
            }), 500

        image_result = result.get("result", {})

        image_data = image_result.get("image")

        if not image_data:
            return jsonify({
                "error": "Görsel verisi alınamadı."
            }), 500

        return jsonify({
            "image": image_data
        })

    except Exception as e:
        logging.exception("Görsel oluşturma hatası")

        return jsonify({
            "error": str(e)
        }), 500


# -----------------------------
# VİDEO
# -----------------------------

@app.route("/video", methods=["POST"])
def video():

    return jsonify({
        "error": "Video oluşturma özelliği henüz hazır değil."
    }), 501


@app.route("/video-durum/<job_id>", methods=["GET"])
def video_durum(job_id):

    return jsonify({
        "status": "error",
        "error": "Video oluşturma özelliği henüz hazır değil."
    }), 501


# -----------------------------
# SUNUCU
# -----------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
