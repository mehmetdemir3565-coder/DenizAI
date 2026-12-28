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
