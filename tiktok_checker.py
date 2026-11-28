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
