import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import imagehash
import requests
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image

HISTORY_FILE = "video_hashes.json"
CLEANED_VIDEO_PATH = os.path.join(tempfile.gettempdir(), "cleaned_tiktok_video.mp4")
DEFAULT_BANNED_WORDS = (
    "kill, murder, suicide, dead, blood, gun, shoot, porn, sexy, "
    "YouTube, Instagram, Facebook, link in bio, scam, fuck, shit, "
    "chết, giết, tự tử, máu me, súng, lừa đảo"
)


def get_secret(key_name: str) -> str:
    try:
        return st.secrets.get(key_name, "")
    except Exception:
        return ""


def run_ffprobe(video_path: str) -> dict:
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        video_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("Không chạy được ffprobe. Hãy kiểm tra lại file packages.txt.")
    return json.loads(result.stdout)


def check_metadata_and_specs(video_path: str, min_duration: int) -> dict:
    data = run_ffprobe(video_path)
    fmt = data.get("format", {})
    streams = data.get("streams", [])

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    issues, warnings = [], []

    suspicious_tags = {}
    all_tags = dict(fmt.get("tags", {}))
    for s in streams:
        all_tags.update(s.get("tags", {}))

    ignored_keys = {"major_brand", "minor_version", "compatible_brands", "language", "handler_name", "vendor_id"}
    for k, v in all_tags.items():
        if k.lower() not in ignored_keys:
            suspicious_tags[k] = v

    if suspicious_tags:
        warnings.append(f"Còn sót {len(suspicious_tags)} thẻ metadata ẩn (đã sẵn sàng bản sạch để tải ở bên dưới).")

    duration = float(fmt.get("duration", 0))
    width = int(video_stream.get("width", 0)) if video_stream else 0
    height = int(video_stream.get("height", 0)) if video_stream else 0

    fps = 0.0
    if video_stream and video_stream.get("r_frame_rate"):
        num, den = video_stream["r_frame_rate"].split("/")
        fps = round(float(num) / float(den), 2) if float(den) != 0 else 0.0

    if duration < min_duration:
        warnings.append(f"Thời lượng {duration:.1f}s ngắn hơn mức cài đặt ({min_duration}s).")
    if width < 720 and height < 720:
        issues.append(f"Độ phân giải thấp ({width}x{height}), dễ bị đánh giá chất lượng kém.")
    if not audio_stream:
        warnings.append("Video không có âm thanh.")

    return {
        "duration": round(duration, 2),
        "resolution": f"{width}x{height}",
        "fps": fps,
        "metadata_tags": suspicious_tags,
        "issues": issues,
        "warnings": warnings,
    }


def clean_video_metadata(input_path: str, output_path: str) -> bool:
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-map", "0:v:0",
        "-map", "0:a?",
        "-dn", "-sn",
        "-map_metadata", "-1",
        "-map_chapters", "-1",
        "-fflags", "+bitexact",
        "-flags:v", "+bitexact",
        "-flags:a", "+bitexact",
        "-c", "copy",
        "-movflags", "+faststart",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0 and os.path.exists(output_path)


def extract_video_fingerprint(video_path: str, sample_count: int = 6) -> list[str]:
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hashes = []
    if total_frames <= 0:
        cap.release()
        return hashes

    step = max(1, total_frames // (sample_count + 1))
    for i in range(1, sample_count + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ret, frame = cap.read()
        if ret:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hashes.append(str(imagehash.phash(Image.fromarray(rgb))))
    cap.release()
    return hashes


def check_local_duplicate(current_hashes: list[str], threshold: int = 10) -> list[dict]:
    if not Path(HISTORY_FILE).exists() or not current_hashes:
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        history = json.load(f)

    matches = []
    cur_objs = [imagehash.hex_to_hash(h) for h in current_hashes]
    for item in history:
        old_objs = [imagehash.hex_to_hash(h) for h in item["hashes"]]
        if len(old_objs) != len(cur_objs):
            continue
        avg_dist = sum(a - b for a, b in zip(cur_objs, old_objs)) / len(cur_objs)
        if avg_dist <= threshold:
            matches.append({
                "Video cũ": item["filename"],
                "Thời gian": item["checked_at"],
                "Độ lệch": round(avg_dist, 1),
            })
    return matches


def save_video_hash(filename: str, hashes: list[str]):
    history = []
    if Path(HISTORY_FILE).exists():
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            history = json.load(f)
    history.append({
        "filename": filename,
        "checked_at": time.strftime("%Y-%m-%d %H:%M"),
        "hashes": hashes,
    })
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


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


def check_ai_audit(video_path: str, api_key: str, model_name: str, banned_words: str) -> dict:
    client = genai.Client(api_key=api_key.strip())
    uploaded_file = client.files.upload(file=video_path)
    try:
        while uploaded_file.state.name == "PROCESSING":
            time.sleep(2)
            uploaded_file = client.files.get(name=uploaded_file.name)

        if uploaded_file.state.name != "ACTIVE":
            raise RuntimeError(f"Lỗi xử lý file trên Gemini: {uploaded_file.state.name}")

        prompt = f"""
        Bạn là chuyên gia kiểm duyệt nội dung TikTok (Community Guidelines & Originality Policy).
        Xem kỹ toàn bộ video và nghe kỹ lời thoại, trả về JSON tiếng Việt theo đúng cấu trúc:
        {{
            "overall_status": "PASS" | "WARNING" | "FAIL",
            "summary": "tóm tắt ngắn gọn đánh giá tổng quan",
            "language_violations": [
                {{"timestamp": "MM:SS", "issue": "từ ngữ vi phạm/nhạy cảm", "severity": "HIGH|MEDIUM|LOW"}}
            ],
            "visual_policy_risks": [
                {{"timestamp": "MM:SS", "issue": "cảnh bạo lực/vũ khí/nhạy cảm", "severity": "HIGH|MEDIUM|LOW"}}
            ],
            "unoriginality_signals": [
                {{"timestamp": "MM:SS", "issue": "watermark/logo nền tảng khác/cảnh tĩnh"}}
            ],
            "audio_notes": "nhận xét về giọng đọc và nhạc nền (có dấu hiệu bản quyền/tạp âm không)",
            "recommendations": ["các bước cần sửa cụ thể trước khi đăng"]
        }}
        Rà soát kỹ các từ nhạy cảm sau (kể cả tiếng Anh, Pháp, Việt): {banned_words}
        """

        response = client.models.generate_content(
            model=model_name.strip(),
            contents=[uploaded_file, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return json.loads(response.text)
    finally:
        try:
            client.files.delete(name=uploaded_file.name)
        except Exception:
            pass


# ================= GIAO DIỆN MOBILE =================
st.set_page_config(page_title="TikTok Video Checker", page_icon="🛡️", layout="centered")
st.title("🛡️ Check Video TikTok")
st.caption("Quét metadata, xóa sạch thẻ ẩn, check trùng lặp và chính sách trước khi đăng.")

saved_gemini = get_secret("GEMINI_API_KEY")
saved_audd = get_secret("AUDD_API_TOKEN")

with st.expander("⚙️ Cài đặt (API Key, Model & Từ cấm)", expanded=not bool(saved_gemini)):
    gemini_key = st.text_input("Gemini API Key", value=saved_gemini, type="password")
    model_name = st.text_input("Gemini Model", value="gemini-flash-latest")
    audd_key = st.text_input("AudD Token (Tùy chọn - Check nhạc)", value=saved_audd, type="password")
    min_dur = st.number_input("Thời lượng tối thiểu (giây)", min_value=5, value=60, step=5)
    banned_list = st.text_area("Danh sách từ khóa cấm", value=DEFAULT_BANNED_WORDS, height=100)

uploaded = st.file_uploader("Chọn video từ thư viện điện thoại (.mp4, .mov)", type=["mp4", "mov"])

if uploaded:
    btn_full = st.button("🚀 Kiểm tra toàn diện & Xóa Metadata", type="primary", use_container_width=True)
    btn_clean_only = st.button("🧹 Chỉ xóa nhanh Metadata (Không chạy AI)", use_container_width=True)

    if btn_full or btn_clean_only:
        tmp_video = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
        tmp_video.write(uploaded.read())
        tmp_video.close()

        try:
            # 1. Kỹ thuật & Metadata + Tự động xóa sạch
            st.subheader("1. Kỹ thuật & Xóa Metadata")
            with st.spinner("Đang quét và làm sạch metadata..."):
                meta = check_metadata_and_specs(tmp_video.name, min_dur)
                clean_ok = clean_video_metadata(tmp_video.name, CLEANED_VIDEO_PATH)
                remaining_tags = len(check_metadata_and_specs(CLEANED_VIDEO_PATH, min_dur)["metadata_tags"]) if clean_ok else -1

            c1, c2 = st.columns(2)
            c1.metric("Thời lượng", f"{meta['duration']}s")
            c2.metric("Độ phân giải", f"{meta['resolution']} ({meta['fps']} fps)")

            c3, c4 = st.columns(2)
            c3.metric("Metadata gốc", len(meta["metadata_tags"]))
            c4.metric("Sau khi làm sạch", f"{remaining_tags} thẻ" if clean_ok else "Lỗi")

            for err in meta["issues"]:
                st.error(err)
            for warn in meta["warnings"]:
                st.warning(warn)

            if clean_ok:
                st.session_state["cleaned_ready"] = True
                st.session_state["cleaned_name"] = f"clean_{Path(uploaded.name).stem}.mp4"
                st.success("Đã tạo xong bản video sạch metadata (giữ nguyên 100% chất lượng gốc). Bấm nút Tải về ở cuối trang.")
            else:
                st.session_state["cleaned_ready"] = False
                st.error("Không xóa được metadata cho định dạng file này.")

            if meta["metadata_tags"]:
                with st.expander("Xem các thẻ metadata gốc đã bị xóa"):
                    st.json(meta["metadata_tags"])

            # Nếu chỉ chọn xóa nhanh thì dừng tại đây
            if btn_full:
                # 2. Trùng lặp
                st.subheader("2. Trùng lặp nội dung")
                with st.spinner("Đang đối chiếu khung hình..."):
                    hashes = extract_video_fingerprint(tmp_video.name)
                    dups = check_local_duplicate(hashes)
                if dups:
                    st.error(f"Phát hiện {len(dups)} video cũ giống nội dung này!")
                    st.table(dups)
                else:
                    st.success("Không trùng lặp với lịch sử đã kiểm tra.")
                st.session_state["last_file"] = uploaded.name
                st.session_state["last_hashes"] = hashes

                # 3. Nhạc bản quyền (AudD)
                if audd_key.strip():
                    st.subheader("3. Bản quyền nhạc (AudD)")
                    with st.spinner("Đang quét nhạc nền..."):
                        music_res = check_music_copyright(tmp_video.name, audd_key)
                    if music_res and music_res.get("result"):
                        song = music_res["result"]
                        st.warning(f"Dính nhạc thương mại: **{song.get('title')}** - {song.get('artist')}")
                    else:
                        st.success("Không phát hiện nhạc thương mại trong 20s đầu.")

                # 4. AI Audit
                st.subheader("4. AI soi Ngôn ngữ & Chính sách")
                if not gemini_key.strip():
                    st.info("Mở mục Cài đặt phía trên để nhập Gemini API Key.")
                else:
                    try:
                        with st.spinner("AI đang xem video và nghe lời thoại (30–60 giây)..."):
                            ai_res = check_ai_audit(tmp_video.name, gemini_key, model_name, banned_list)

                        status = ai_res.get("overall_status", "WARNING")
                        if status == "PASS":
                            st.success(f"AN TOÀN — {ai_res.get('summary')}")
                        elif status == "WARNING":
                            st.warning(f"CẦN LƯU Ý — {ai_res.get('summary')}")
                        else:
                            st.error(f"NGUY CƠ VI PHẠM CAO — {ai_res.get('summary')}")

                        lv = ai_res.get("language_violations", [])
                        if lv:
                            st.markdown("**🗣️ Lỗi ngôn ngữ / Từ nhạy cảm:**")
                            st.table(lv)

                        vp = ai_res.get("visual_policy_risks", [])
                        if vp:
                            st.markdown("**👁️ Rủi ro hình ảnh:**")
                            st.table(vp)

                        uo = ai_res.get("unoriginality_signals", [])
                        if uo:
                            st.markdown("**🔍 Dấu hiệu kém gốc / Watermark:**")
                            st.table(uo)

                        st.markdown(f"**🎵 Âm thanh:** {ai_res.get('audio_notes', '')}")

                        recs = ai_res.get("recommendations", [])
                        if recs:
                            st.markdown("**🛠️ Cần sửa trước khi đăng:**")
                            for r in recs:
                                st.markdown(f"- {r}")
                    except Exception as e:
                        st.error(f"Lỗi khi gọi AI ({model_name}): {e}")
        finally:
            if os.path.exists(tmp_video.name):
                os.remove(tmp_video.name)

# ================= TẢI VIDEO SẠCH & LƯU LỊCH SỬ =================
if st.session_state.get("cleaned_ready") and os.path.exists(CLEANED_VIDEO_PATH):
    st.divider()
    with open(CLEANED_VIDEO_PATH, "rb") as f:
        st.download_button(
            label="⬇️ Tải video sạch Metadata về điện thoại",
            data=f,
            file_name=st.session_state.get("cleaned_name", "clean_video.mp4"),
            mime="video/mp4",
            type="primary",
            use_container_width=True,
        )

if "last_hashes" in st.session_state:
    if st.button("💾 Lưu vào lịch sử chống trùng lặp", use_container_width=True):
        save_video_hash(st.session_state["last_file"], st.session_state["last_hashes"])
        st.success(f"Đã lưu `{st.session_state['last_file']}`.")
