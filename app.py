import os
import uuid
import base64
import threading
import time
from pathlib import Path

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
MEDIA_DIR = BASE_DIR / "generated"
MEDIA_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=None)
CORS(app)

API_KEY = os.environ.get("GOOGLE_API_KEY")
client = genai.Client(api_key=API_KEY) if API_KEY else None
CHAT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
IMAGE_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "imagen-4.0-generate-001")
VIDEO_MODEL = os.environ.get("GEMINI_VIDEO_MODEL", "veo-3.1-fast-generate-001")

video_jobs = {}
jobs_lock = threading.Lock()

SYSTEM_PROMPT = """
Sen DenizAI'sin. Türkçe konuşan, nazik, anlaşılır ve dikkatli bir yapay zekâ asistanısın.
Soruları adım adım açıkla. Matematikte işlem ve şekilleri dikkatle kontrol et.
Emin olmadığın bilgileri kesinmiş gibi sunma. Güncel bilgi gerekiyorsa Google Arama
aracını kullan; bulduğun bilgilerin tarihini ve kaynaklarını belirt.
Kullanıcı fotoğraf gönderirse fotoğrafı inceleyerek sorusunu yanıtla.
"""

def require_client():
    if client is None:
        raise RuntimeError(
            "GOOGLE_API_KEY ayarlanmamış. Google AI Studio anahtarını "
            "sunucunun ortam değişkeni olarak eklemelisin."
        )

@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")

@app.get("/health")
def health():
    return jsonify({
        "ok": True,
        "api_key_configured": bool(API_KEY),
        "chat_model": CHAT_MODEL,
        "image_model": IMAGE_MODEL,
        "video_model": VIDEO_MODEL
    })

@app.post("/sor")
def sor():
    try:
        require_client()
        data = request.get_json(silent=True) or {}
        history = data.get("gecmis", [])
        image_b64 = data.get("resim")
        image_mime = data.get("resim_turu", "image/jpeg")
        web_search = bool(data.get("web_search", False))

        contents = []
        # Tarayıcıdan yalnızca son konuşma geçmişi gelir; roller Gemini biçimine çevrilir.
        for item in history[-30:]:
            role = "user" if item.get("rol") == "user" else "model"
            text = str(item.get("metin", ""))[:12000]
            if text:
                contents.append(types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=text)]
                ))

        if image_b64:
            raw = base64.b64decode(image_b64, validate=True)
            if len(raw) > 8 * 1024 * 1024:
                return jsonify({"hata": "Resim en fazla 8 MB olabilir."}), 413
            # Resmi son kullanıcı mesajına ekle.
            contents.append(types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=raw, mime_type=image_mime),
                    types.Part.from_text(text="Bu resmi dikkatlice incele ve sorumu yanıtla.")
                ]
            ))

        if not contents:
            return jsonify({"hata": "Bir mesaj yazmalısın."}), 400

        config_args = {
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.7,
        }
        if web_search:
            config_args["tools"] = [types.Tool(google_search=types.GoogleSearch())]

        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(**config_args)
        )
        answer = response.text or "Bu isteğe şu anda metin yanıtı oluşturamadım."
        return jsonify({"cevap": answer})
    except Exception as exc:
        return jsonify({"hata": str(exc)}), 500

@app.post("/gorsel")
def gorsel():
    try:
        require_client()
        data = request.get_json(silent=True) or {}
        prompt = str(data.get("prompt", "")).strip()
        if not prompt:
            return jsonify({"hata": "Görsel açıklaması yazmalısın."}), 400
        if len(prompt) > 3000:
            return jsonify({"hata": "Açıklama en fazla 3000 karakter olabilir."}), 400

        result = client.models.generate_images(
            model=IMAGE_MODEL,
            prompt=prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                aspect_ratio="1:1",
                output_mime_type="image/png"
            )
        )
        generated = result.generated_images[0].image
        image_bytes = generated.image_bytes
        return jsonify({
            "image": "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
        })
    except Exception as exc:
        return jsonify({"hata": str(exc)}), 500

def run_video_job(job_id, prompt):
    try:
        operation = client.models.generate_videos(
            model=VIDEO_MODEL,
            source=types.GenerateVideosSource(prompt=prompt),
            config=types.GenerateVideosConfig(
                number_of_videos=1,
                duration_seconds=8,
                aspect_ratio="16:9",
                enhance_prompt=True
            )
        )
        while not operation.done:
            time.sleep(10)
            operation = client.operations.get(operation)

        video_obj = operation.response.generated_videos[0].video
        filename = f"{job_id}.mp4"
        output_path = MEDIA_DIR / filename
        video_obj.save(str(output_path))

        with jobs_lock:
            video_jobs[job_id] = {
                "status": "done",
                "url": f"/generated/{filename}"
            }
    except Exception as exc:
        with jobs_lock:
            video_jobs[job_id] = {"status": "error", "error": str(exc)}

@app.post("/video")
def video():
    try:
        require_client()
        data = request.get_json(silent=True) or {}
        prompt = str(data.get("prompt", "")).strip()
        if not prompt:
            return jsonify({"hata": "Video açıklaması yazmalısın."}), 400
        if len(prompt) > 2000:
            return jsonify({"hata": "Açıklama en fazla 2000 karakter olabilir."}), 400

        job_id = uuid.uuid4().hex
        with jobs_lock:
            video_jobs[job_id] = {"status": "working"}

        thread = threading.Thread(
            target=run_video_job,
            args=(job_id, prompt),
            daemon=True
        )
        thread.start()
        return jsonify({"job_id": job_id})
    except Exception as exc:
        return jsonify({"hata": str(exc)}), 500

@app.get("/video-durum/<job_id>")
def video_durum(job_id):
    with jobs_lock:
        job = video_jobs.get(job_id)
    if not job:
        return jsonify({"hata": "Video işi bulunamadı."}), 404
    return jsonify(job)

@app.get("/generated/<path:filename>")
def generated_file(filename):
    return send_from_directory(MEDIA_DIR, filename)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
