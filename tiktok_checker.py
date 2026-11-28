import json
import os
import re
import subprocess
import tempfile
import time
import urllib.parse
from pathlib import Path

import cv2
import numpy as np
import requests
import streamlit as st
from google import genai
from google.genai import types

CLEANED_VIDEO_PATH = os.path.join(tempfile.gettempdir(), "cleaned_tiktok_beta.mp4")
DEFAULT_BANNED_WORDS = (
    "kill, murder, suicide, dead, blood, gun, shoot, porn, sexy, "
    "YouTube, Instagram, Facebook, link in bio, scam, fuck, shit, "
    "like and follow, follow for part 2, "
    "chết, giết, tự tử, máu me, súng, lừa đảo, thả tim, theo dõi"
)
IGNORED_TAGS = {"major_brand", "minor_version", "compatible_brands", "language", "vendor_id"}


def get_secret(key_name: str) -> str:
    try:
        return st.secrets.get(key_name, "")
    except Exception:
        return ""


def fmt_time(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def run_ffprobe(video_path: str) -> dict:
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", video_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("Không chạy được ffprobe. Kiểm tra lại file packages.txt.")
    return json.loads(result.stdout)


def parse_fps(rate_str: str) -> float:
    if not rate_str or "/" not in rate_str:
        return 0.0
    num, den = rate_str.split("/")
    return round(float(num) / float(den), 2) if float(den) != 0 else 0.0


def filter_suspicious_tags(raw_tags: dict) -> dict:
    found = {}
    for k, v in raw_tags.items():
        val = str(v).strip()
        if not val or k.lower() in IGNORED_TAGS:
            continue
        if k.lower() == "handler_name" and val.lower() in {"videohandler", "soundhandler"}:
            continue
        found[k] = val
    return found


def check_metadata_and_specs(video_path: str, min_duration: int) -> dict:
    data = run_ffprobe(video_path)
    fmt = data.get("format", {})
    streams = data.get("streams", [])

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    issues, warnings = [], []

    # Tách riêng Metadata Video/File và Metadata Âm thanh
    vid_raw = dict(fmt.get("tags", {}))
    if v_stream:
        vid_raw.update(v_stream.get("tags", {}))
    vid_tags = filter_suspicious_tags(vid_raw)
    aud_tags = filter_suspicious_tags(a_stream.get("tags", {}) if a_stream else {})

    if vid_tags or aud_tags:
        warnings.append(
            f"Phát hiện {len(vid_tags)} thẻ ẩn ở Video/File và {len(aud_tags)} thẻ ẩn ở luồng Âm thanh (đã tự động tẩy sạch)."
        )

    duration = float(fmt.get("duration", 0))
    if duration < 60:
        issues.append(f"Thời lượng {duration:.1f}s (< 60s): KHÔNG ĐỦ ĐIỀU KIỆN tính tiền TikTok Beta.")
    elif duration < max(65, min_duration):
        warnings.append(f"Thời lượng {duration:.1f}s sát mốc 1 phút: nên để từ 65s trở lên tránh lỗi làm tròn.")

    width = int(v_stream.get("width", 0)) if v_stream else 0
    height = int(v_stream.get("height", 0)) if v_stream else 0
    short_side = min(width, height)
    bitrate_mbps = round(float(fmt.get("bit_rate", 0)) / 1_000_000, 2)

    if short_side < 720:
        issues.append(f"Độ phân giải quá thấp ({width}x{height}), dễ bị đánh lỗi Chất lượng thấp.")
    elif short_side < 1080:
        warnings.append(f"Độ phân giải {width}x{height} chưa đạt chuẩn 1080p (nên xuất tối thiểu 1080p).")
    if width > height:
        warnings.append(f"Video đang ở khung hình ngang ({width}x{height}): dễ giảm phân phối so với khung dọc/3:4.")
    if 0 < bitrate_mbps < 2.5:
        warnings.append(f"Bitrate thấp ({bitrate_mbps} Mbps): nén hơi nặng, dễ bị hiểu nhầm là quay màn hình.")

    r_fps = parse_fps(v_stream.get("r_frame_rate", "0/1")) if v_stream else 0.0
    avg_fps = parse_fps(v_stream.get("avg_frame_rate", "0/1")) if v_stream else 0.0
    if avg_fps < 24:
        issues.append(f"FPS quá thấp ({avg_fps} fps), video dễ bị đánh chất lượng thấp.")
    elif abs(r_fps - avg_fps) > 1.5:
        warnings.append(f"Khung hình biến thiên VFR (r={r_fps}, avg={avg_fps}): nên xuất cố định 30 hoặc 60 fps.")

    has_audio = a_stream is not None
    aud_info = "Không có tiếng"
    if has_audio:
        codec = str(a_stream.get("codec_name", "?")).upper()
        sr = a_stream.get("sample_rate", "?")
        aud_info = f"{codec} {sr}Hz"
    else:
        issues.append("Video KHÔNG có đường tiếng (âm thanh).")

    return {
        "duration": round(duration, 2),
        "resolution": f"{width}x{height}",
        "fps": avg_fps,
        "bitrate_mbps": bitrate_mbps,
        "has_audio": has_audio,
        "audio_info": aud_info,
        "video_tags": vid_tags,
        "audio_tags": aud_tags,
        "issues": issues,
        "warnings": warnings,
    }


def clean_video_and_audio_metadata(
    input_path: str,
    output_path: str,
    has_audio: bool,
    reencode_audio: bool = True,
) -> bool:
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-map", "0:v:0",
    ]
    if has_audio:
        cmd += ["-map", "0:a:0?"]
    else:
        cmd += ["-an"]

    cmd += [
        "-dn", "-sn",
        "-map_metadata", "-1",
        "-map_metadata:s:v", "-1",
        "-map_chapters", "-1",
        "-fflags", "+bitexact",
        "-flags:v", "+bitexact",
        "-c:v", "copy",
        "-metadata:s:v:0", "handler_name=",
        "-metadata:s:v:0", "title=",
    ]

    if has_audio:
        cmd += [
            "-map_metadata:s:a", "-1",
            "-flags:a", "+bitexact",
            "-metadata:s:a:0", "handler_name=",
            "-metadata:s:a:0", "title=",
        ]
        if reencode_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
        else:
            cmd += ["-c:a", "copy"]

    cmd += ["-movflags", "+faststart", output_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0 and os.path.exists(output_path)


def analyze_visual_beta_risks(video_path: str, max_shot_sec: int = 7) -> dict:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps)))
    qr_detector = cv2.QRCodeDetector()

    frame_idx, sec_idx = 0, 0
    prev_small, prev_hist = None, None
    static_run, total_static_secs, shot_run, black_bar_hits = 0, 0, 1, 0
    static_segments, long_shots, blur_scores, qr_timestamps, end_frames_info = [], [], [], [], []

    while True:
        if not cap.grab():
            break
        if frame_idx % step == 0:
            ret, frame = cap.retrieve()
            if not ret:
                break

            h, w = frame.shape[:2]
            resized = cv2.resize(frame, (360, max(1, int(h * (360.0 / max(w, 1))))))
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (128, 128))
            blur_scores.append(cv2.Laplacian(gray, cv2.CV_64F).var())

            if sec_idx % 2 == 0:
                rh, rw = gray.shape
                bh, bw = max(1, int(rh * 0.10)), max(1, int(rw * 0.10))
                if (np.mean(gray[:bh, :]) < 12 and np.mean(gray[-bh:, :]) < 12) or (
                    np.mean(gray[:, :bw]) < 12 and np.mean(gray[:, -bw:]) < 12
                ):
                    black_bar_hits += 1

            if sec_idx % 3 == 0:
                try:
                    qr_text, _, _ = qr_detector.detectAndDecode(resized)
                    if qr_text:
                        qr_timestamps.append(fmt_time(sec_idx))
                except Exception:
                    pass

            hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist)
            diff_val = 99.0
            if prev_small is not None:
                diff_val = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
                if diff_val < 1.8:
                    static_run += 1
                    total_static_secs += 1
                else:
                    if static_run >= 3:
                        static_segments.append(f"{fmt_time(sec_idx - static_run)}–{fmt_time(sec_idx)} ({static_run}s)")
                    static_run = 0

                if cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL) > 0.90:
                    shot_run += 1
                else:
                    if shot_run >= max_shot_sec:
                        long_shots.append(f"{fmt_time(sec_idx - shot_run)}–{fmt_time(sec_idx)} ({shot_run}s)")
                    shot_run = 1

            end_frames_info.append((sec_idx, float(np.mean(gray)), diff_val))
            if len(end_frames_info) > 4:
                end_frames_info.pop(0)

            prev_small, prev_hist = small, hist
            sec_idx += 1
        frame_idx += 1

    cap.release()
    if static_run >= 3:
        static_segments.append(f"{fmt_time(sec_idx - static_run)}–{fmt_time(sec_idx)} ({static_run}s)")
    if shot_run >= max_shot_sec:
        long_shots.append(f"{fmt_time(sec_idx - shot_run)}–{fmt_time(sec_idx)} ({shot_run}s)")

    issues, warnings = [], []
    total_secs = max(1, sec_idx)
    static_ratio = round((total_static_secs / total_secs) * 100, 1)

    if static_ratio >= 25:
        issues.append(f"Tỷ lệ khung hình đứng yên cao ({static_ratio}%): nguy cơ cao bị đánh Slideshow.")
    elif static_segments:
        warnings.append(f"Có {len(static_segments)} đoạn đứng hình: {', '.join(static_segments[:5])}.")
    if long_shots:
        warnings.append(f"Có {len(long_shots)} cảnh dài >= {max_shot_sec}s chưa cắt nhịp: {', '.join(long_shots[:5])}.")
    if (black_bar_hits / max(1, (total_secs + 1) // 2)) >= 0.6:
        warnings.append("Phát hiện viền đen lớn ở mép khung hình (Letterbox/Pillarbox).")
    if qr_timestamps:
        issues.append(f"Phát hiện mã QR lọt khung hình tại mốc: {', '.join(qr_timestamps[:5])}.")

    median_blur = float(np.median(blur_scores)) if blur_scores else 100.0
    if median_blur < 35:
        warnings.append(f"Hình ảnh khá mờ/thiếu chi tiết (điểm nét {median_blur:.0f}).")
    if end_frames_info:
        if sum(1 for _, br, _ in end_frames_info[-3:] if br < 12) >= 2:
            warnings.append("3 giây cuối bị màn hình đen (kiểm tra outro CapCut hoặc đoạn thừa).")
        elif sum(1 for _, _, df in end_frames_info[-3:] if df < 1.8) >= 2:
            warnings.append("3 giây cuối bị đứng hình tĩnh (dễ bị nghi kéo thời lượng padding).")

    return {
        "static_ratio": static_ratio,
        "long_shots_count": len(long_shots),
        "qr_count": len(qr_timestamps),
        "issues": issues,
        "warnings": warnings,
    }
def analyze_audio_health(video_path: str) -> dict:
    cmd = ["ffmpeg", "-i", video_path, "-af", "silencedetect=noise=-35dB:d=2.5,volumedetect", "-f", "null", "-"]
    log = subprocess.run(cmd, capture_output=True, text=True).stderr
    starts = re.findall(r"silence_start:\s*([\d\.]+)", log)
    durs = re.findall(r"silence_duration:\s*([\d\.]+)", log)
    mean_m = re.search(r"mean_volume:\s*([-\d\.]+)\s*dB", log)
    max_m = re.search(r"max_volume:\s*([-\d\.]+)\s*dB", log)

    mean_vol = float(mean_m.group(1)) if mean_m else None
    max_vol = float(max_m.group(1)) if max_m else None
    silences = [f"{fmt_time(float(s))} (im {float(d):.1f}s)" for s, d in zip(starts, durs)]

    warnings = []
    if silences:
        warnings.append(f"Có {len(silences)} khoảng lặng mất tiếng >= 2.5s: {', '.join(silences[:5])}.")
    if mean_vol is not None and mean_vol < -30:
        warnings.append(f"Âm lượng trung bình nhỏ ({mean_vol} dB), nên đẩy tiếng rõ hơn.")
    if max_vol is not None and max_vol >= -0.1:
        warnings.append(f"Âm lượng chạm đỉnh ({max_vol} dB), dễ bị rè/vỡ tiếng.")

    return {"mean_vol": mean_vol, "warnings": warnings}


def check_music_copyright(video_path: str, audd_token: str) -> dict | None:
    if not audd_token.strip():
        return None
    tmp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp_audio.close()
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-t", "20", "-vn", "-acodec", "libmp3lame", "-q:a", "4", tmp_audio.name],
            capture_output=True,
        )
        with open(tmp_audio.name, "rb") as audio_file:
            resp = requests.post(
                "https://api.audd.io/",
                data={"api_token": audd_token.strip()},
                files={"file": audio_file},
                timeout=30,
            )
        return resp.json()
    finally:
        if os.path.exists(tmp_audio.name):
            os.remove(tmp_audio.name)


def check_ai_audit(
    video_path: str,
    api_key: str,
    primary_model: str,
    fallback_model: str,
    banned_words: str,
    target_market: str,
) -> tuple[dict, str]:
    client = genai.Client(api_key=api_key.strip())
    uploaded_file = client.files.upload(file=video_path)
    try:
        while uploaded_file.state.name == "PROCESSING":
            time.sleep(2)
            uploaded_file = client.files.get(name=uploaded_file.name)
        if uploaded_file.state.name != "ACTIVE":
            raise RuntimeError(f"Lỗi xử lý file trên Gemini: {uploaded_file.state.name}")

        prompt = f"""
        Bạn là chuyên gia kiểm duyệt khắt khe chương trình TikTok Beta (Creator Rewards Program) cho thị trường {target_market}.
        Xem kỹ từng giây hình ảnh, đọc toàn bộ chữ trên màn hình (OCR), nghe kỹ lời thoại và âm thanh, trả về JSON tiếng Việt:
        {{
            "overall_status": "PASS" | "WARNING" | "FAIL",
            "originality_score": 0,
            "summary": "nhận xét ngắn gọn khả năng kiếm tiền Beta và nguy cơ bị đánh Unoriginal",
            "needs_aigc_label": true | false,
            "aigc_reason": "giải thích ngắn nếu có cảnh AI chân thực cần bật nhãn AIGC",
            "voice_violations": [{{"timestamp": "MM:SS", "issue": "từ cấm/nhạy cảm/nhắc nền tảng khác trong lời nói", "severity": "HIGH|MEDIUM|LOW"}}],
            "onscreen_text_violations": [{{"timestamp": "MM:SS", "issue": "lỗi chữ hiển thị trên màn hình/phụ đề", "severity": "HIGH|MEDIUM|LOW"}}],
            "visual_beta_traps": [{{"timestamp": "MM:SS", "issue": "watermark/logo/outro CapCut/thanh pin-giờ/split-screen/bạo lực vũ khí", "severity": "HIGH|MEDIUM|LOW"}}],
            "audio_assessment": "đánh giá giọng đọc (có giống giọng AI spam không), nhạc nền và tiếng gốc",
            "tiktok_search_queries": ["3 đến 4 từ khóa ngắn bằng ngôn ngữ {target_market} để dò nhanh trên TikTok xem nguồn gốc đã có ai nổ view chưa"],
            "recommendations": ["các bước sửa cụ thể trước khi đăng"]
        }}
        Rà soát kỹ các từ nhạy cảm sau (Anh, Pháp, Việt): {banned_words}
        """

        attempts = [(primary_model.strip(), 0), (primary_model.strip(), 6)]
        if fallback_model.strip() and fallback_model.strip() != primary_model.strip():
            attempts.append((fallback_model.strip(), 3))

        last_err = None
        for model_to_use, delay_sec in attempts:
            if delay_sec > 0:
                time.sleep(delay_sec)
            try:
                response = client.models.generate_content(
                    model=model_to_use,
                    contents=[uploaded_file, prompt],
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
                )
                raw = response.text.strip()
                if raw.startswith("```"):
                    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S)
                return json.loads(raw), model_to_use
            except Exception as e:
                last_err = e
                if any(c in str(e) for c in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
                    continue
                raise e
        raise last_err
    finally:
        try:
            client.files.delete(name=uploaded_file.name)
        except Exception:
            pass


# ================= GIAO DIỆN MOBILE =================
st.set_page_config(page_title="TikTok Beta Shield", page_icon="🛡️", layout="centered")
st.title("🛡️ Check Video TikTok Beta")
st.caption("Xóa sạch metadata Video + Âm thanh chèn vào & quét bẫy tắt kiếm tiền trước khi bắn sang máy Beta.")

saved_gemini = get_secret("GEMINI_API_KEY")
saved_audd = get_secret("AUDD_API_TOKEN")

with st.expander("⚙️ Cài đặt (API Key, Model, Âm thanh & Từ cấm)", expanded=not bool(saved_gemini)):
    gemini_key = st.text_input("Gemini API Key", value=saved_gemini, type="password")
    c_m1, c_m2 = st.columns(2)
    primary_model = c_m1.text_input("Model chính", value="gemini-3.8-flash")
    fallback_model = c_m2.text_input("Model dự phòng (khi 503)", value="gemini-3.0-flash")
    target_market = st.selectbox("Thị trường kênh Beta", ["US / UK (Tiếng Anh)", "Pháp (Tiếng Pháp)", "Đức / Châu Âu", "Khác"])
    c_s1, c_s2 = st.columns(2)
    min_dur = c_s1.number_input("Thời lượng an toàn (giây)", min_value=60, value=65, step=5)
    max_shot = c_s2.number_input("Cảnh báo cắt nhịp chậm (giây)", min_value=4, value=7, step=1)
    reencode_audio = st.checkbox(
        "Tẩy sâu luồng âm thanh (Tái mã hóa AAC 48kHz — xóa 100% dấu vết file tiếng chèn vào)",
        value=True,
    )
    audd_key = st.text_input("AudD Token (Tùy chọn - Check nhạc)", value=saved_audd, type="password")
    banned_list = st.text_area("Danh sách từ khóa cấm", value=DEFAULT_BANNED_WORDS, height=90)

uploaded = st.file_uploader("Chọn video từ thư viện máy phụ (.mp4, .mov)", type=["mp4", "mov"])

if uploaded:
    btn_full = st.button("🚀 Quét toàn diện Beta & Tẩy Metadata Video/Audio", type="primary", use_container_width=True)
    btn_clean_only = st.button("🧹 Chỉ tẩy nhanh Metadata Video + Âm thanh", use_container_width=True)

    if btn_full or btn_clean_only:
        tmp_video = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
        tmp_video.write(uploaded.read())
        tmp_video.close()

        try:
            # 1. Thông số Beta & Xóa Metadata Video + Audio
            st.subheader("1. Thông số Beta & Tẩy Metadata (Video + Âm thanh)")
            with st.spinner("Đang quét và tẩy sạch metadata video lẫn luồng âm thanh..."):
                meta = check_metadata_and_specs(tmp_video.name, int(min_dur))
                clean_ok = clean_video_and_audio_metadata(
                    tmp_video.name, CLEANED_VIDEO_PATH, meta["has_audio"], reencode_audio
                )
                clean_meta = check_metadata_and_specs(CLEANED_VIDEO_PATH, int(min_dur)) if clean_ok else None

            c1, c2, c3 = st.columns(3)
            c1.metric("Thời lượng", f"{meta['duration']}s")
            c2.metric("Khung hình", meta["resolution"])
            c3.metric("FPS / Bitrate", f"{meta['fps']} / {meta['bitrate_mbps']}M")

            c4, c5 = st.columns(2)
            rem_v = len(clean_meta["video_tags"]) if clean_meta else "Lỗi"
            rem_a = len(clean_meta["audio_tags"]) if clean_meta else "Lỗi"
            c4.metric("Metadata Video/File", f"{len(meta['video_tags'])} → {rem_v} thẻ")
            c5.metric("Metadata Âm thanh", f"{len(meta['audio_tags'])} → {rem_a} thẻ")

            for err in meta["issues"]:
                st.error(err)
            for warn in meta["warnings"]:
                st.warning(warn)

            if clean_ok and clean_meta:
                st.session_state["cleaned_ready"] = True
                st.session_state["cleaned_name"] = f"clean_{Path(uploaded.name).stem}.mp4"
                mode_note = f"đã tái mã hóa sạch tiếng ({clean_meta['audio_info']})" if (reencode_audio and meta["has_audio"]) else "giữ nguyên luồng gốc"
                st.success(f"Hoàn tất bản sạch 0 metadata Video + Âm thanh ({mode_note}, giữ nguyên 100% độ nét hình). Tải về ở cuối trang.")
            else:
                st.session_state["cleaned_ready"] = False
                st.error("Không xử lý được metadata cho định dạng file này.")

            if meta["video_tags"] or meta["audio_tags"]:
                with st.expander("Xem chi tiết thẻ metadata Video & Âm thanh đã bị tẩy sạch"):
                    st.json({"video_file_tags": meta["video_tags"], "audio_stream_tags": meta["audio_tags"]})

            if btn_full:
                # 2. Quét bẫy Hình ảnh (OpenCV)
                st.subheader("2. Soi Bẫy Hình ảnh & Nhịp dựng")
                with st.spinner("Đang quét từng giây tìm đứng hình, cảnh dài, viền đen, mã QR..."):
                    vis = analyze_visual_beta_risks(tmp_video.name, int(max_shot))

                v1, v2, v3 = st.columns(3)
                v1.metric("Đứng hình", f"{vis['static_ratio']}%")
                v2.metric("Cảnh dài", f"{vis['long_shots_count']} đoạn")
                v3.metric("Mã QR", f"{vis['qr_count']}")

                if not vis["issues"] and not vis["warnings"]:
                    st.success("Nhịp dựng, khung hình và 3 giây cuối sạch sẽ.")
                else:
                    for err in vis["issues"]:
                        st.error(err)
                    for warn in vis["warnings"]:
                        st.warning(warn)

                # 3. Âm thanh & Nhạc bản quyền
                st.subheader("3. Sức khỏe Âm thanh & Bản quyền nhạc")
                with st.spinner("Đang kiểm tra khoảng lặng và mức âm lượng..."):
                    aud = analyze_audio_health(tmp_video.name)

                if not aud["warnings"]:
                    st.success(f"Âm thanh ổn định (Trung bình: {aud['mean_vol']} dB, không có khoảng lặng dài).")
                else:
                    for warn in aud["warnings"]:
                        st.warning(warn)

                if audd_key.strip():
                    with st.spinner("Đang đối chiếu nhạc bản quyền (AudD)..."):
                        music_res = check_music_copyright(tmp_video.name, audd_key)
                    if music_res and music_res.get("result"):
                        song = music_res["result"]
                        st.error(f"Dính nhạc bản quyền: **{song.get('title')}** - {song.get('artist')}")
                    else:
                        st.success("AudD: Không phát hiện nhạc thương mại trong 20s đầu.")

                # 4. AI Audit chuyên sâu TikTok Beta
                st.subheader("4. AI Soi Chính sách & Nguyên gốc Beta")
                if not gemini_key.strip():
                    st.info("Mở mục Cài đặt phía trên để nhập Gemini API Key.")
                else:
                    try:
                        with st.spinner("AI đang xem video, đọc chữ màn hình và nghe lời thoại (tự thử lại nếu 503)..."):
                            ai_res, used_model = check_ai_audit(
                                tmp_video.name, gemini_key, primary_model, fallback_model, banned_list, target_market
                            )

                        score = ai_res.get("originality_score", "N/A")
                        status = ai_res.get("overall_status", "WARNING")
                        header_msg = f"[Điểm Nguyên gốc: {score}/100 | Model: {used_model}] — {ai_res.get('summary', '')}"

                        if status == "PASS":
                            st.success(f"AN TOÀN — {header_msg}")
                        elif status == "WARNING":
                            st.warning(f"CẦN LƯU Ý — {header_msg}")
                        else:
                            st.error(f"NGUY CƠ TẮT TIỀN / GẬY CAO — {header_msg}")

                        if ai_res.get("needs_aigc_label"):
                            st.info(f"🏷️ **Nên bật nhãn AI (AIGC):** {ai_res.get('aigc_reason', '')}")

                        for title, key in [
                            ("**🗣️ Lỗi lời thoại / Từ nhạy cảm:**", "voice_violations"),
                            ("**🔤 Lỗi chữ hiển thị trên màn hình (OCR):**", "onscreen_text_violations"),
                            ("**👁️ Bẫy hình ảnh / Watermark / Bạo lực:**", "visual_beta_traps"),
                        ]:
                            rows = ai_res.get(key, [])
                            if rows:
                                st.markdown(title)
                                st.table(rows)

                        st.markdown(f"**🎵 Đánh giá giọng đọc & nhạc nền:** {ai_res.get('audio_assessment', '')}")

                        recs = ai_res.get("recommendations", [])
                        if recs:
                            st.markdown("**🛠️ Cần sửa trước khi đăng:**")
                            for r in recs:
                                st.markdown(f"- {r}")

                        queries = ai_res.get("tiktok_search_queries", [])
                        if queries:
                            st.markdown("**🔎 Dò nhanh trên TikTok xem nguồn này đã có ai nổ view chưa:**")
                            for q in queries[:4]:
                                url = f"[https://www.tiktok.com/search?q=](https://www.tiktok.com/search?q=){urllib.parse.quote(str(q))}"
                                st.link_button(f"🔍 Tìm trên TikTok: {q}", url, use_container_width=True)
                    except Exception as e:
                        st.error(f"Lỗi khi gọi AI: {e}")
        finally:
            if os.path.exists(tmp_video.name):
                os.remove(tmp_video.name)

if st.session_state.get("cleaned_ready") and os.path.exists(CLEANED_VIDEO_PATH):
    st.divider()
    with open(CLEANED_VIDEO_PATH, "rb") as f:
        st.download_button(
            label="⬇️ Tải video sạch 0 Metadata (Video + Audio)",
            data=f,
            file_name=st.session_state.get("cleaned_name", "clean_beta_video.mp4"),
            mime="video/mp4",
            type="primary",
            use_container_width=True,
        )
