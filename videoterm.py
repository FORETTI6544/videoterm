#!/usr/bin/env python3
# videoterm — играет любое видео в терминале чистыми символами, со звуком.
# По умолчанию — шрифт Брайля (U+2800..U+28FF): каждый символ = сетка 2x4
# «пикселей», которые мы включаем/выключаем через дизеринг. Никакого
# закрашивания фона, как в mpv --vo-caca, — только настоящие глифы.
#
# Зависимости: python3 + numpy + ffmpeg/ffplay в PATH.
# Управление: q — выход, пробел — пауза, стрелки — ±10 секунд.
#
# Примеры:
#   ./videoterm.py movie.mp4
#   ./videoterm.py clip.mkv --mode ascii --gamma 1.3
#   ./videoterm.py video.webm --cols 160 --dither bayer8

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

# Раскладка брайлевских точек: бит для (строка, столбец) внутри ячейки 4x2.
BRAILLE_BITS = np.array([[1, 8], [2, 16], [4, 32], [64, 128]], dtype=np.uint8)

# Готовые таблицы символов.
CHARSETS = {
    "braille": None,  # собирается динамически
    "ascii": " .:-=+*#%@",
    "shades": " ░▒▓█",
    "blocks": " ▁▂▃▄▅▆▇█",
}

# Матрица Байера 8x8 для упорядоченного дизеринга (даёт псевдо-градации серого).
BAYER8 = np.array([[0, 32, 8, 40, 2, 34, 10, 42],
                   [48, 16, 56, 24, 50, 18, 58, 26],
                   [12, 44, 4, 36, 14, 46, 6, 38],
                   [60, 28, 52, 20, 62, 30, 54, 22],
                   [3, 35, 11, 43, 1, 33, 9, 41],
                   [51, 19, 59, 27, 49, 17, 57, 25],
                   [15, 47, 7, 39, 13, 45, 5, 37],
                   [63, 31, 55, 23, 61, 29, 53, 21]], dtype=np.float32) / 64.0

BAYER4 = BAYER8[::2, ::2]


def braille_lut():
    """256 UTF-8 последовательностей U+2800+i как таблица (256, 3) uint8."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i in range(256):
        lut[i] = (0xE2, 0xA0 + (i >> 6), 0x80 + (i & 0x3F))
    return lut


def probe(path):
    """Достаёт ширину, высоту, fps, длительность и наличие аудио через ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, check=True).stdout.split()
    w, h = int(out[0]), int(out[1])
    num, den = out[2].split("/")
    fps = float(num) / float(den) or 24.0
    dur_s = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True).stdout.strip()
    duration = float(dur_s) if dur_s.replace(".", "", 1).isdigit() else 0.0
    has_audio = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=codec_type",
         "-of", "csv=p=0", path],
        capture_output=True, text=True).stdout.strip() != ""
    return w, h, min(fps, 60.0), duration, has_audio


def fit_grid(term_cols, term_rows, video_w, video_h, cell_px_w, cell_px_h):
    """Подбирает размер сетки ячеек под терминал, сохраняя пропорции видео.
    cell_px_w/h — сколько «пикселей» кадра попадает в одну ячейку по осям."""
    # Экранный аспект ячейки (символ примерно в 2 раза выше своей ширины).
    cell_aspect = 0.5 * cell_px_w / cell_px_h
    target = video_w / video_h
    cols = term_cols
    rows = round(cols * cell_aspect / target)
    if rows > term_rows:
        rows = term_rows
        cols = round(rows * target / cell_aspect)
    return max(cols, 20), max(rows, 6)


def render_braille(img, gamma, dither):
    """img: (rows*4, cols*2) float 0..1 -> байты глифов Брайля."""
    rows4, cols2 = img.shape
    rows, cols = rows4 // 4, cols2 // 2
    if dither:
        b = BAYER8 if dither == "bayer8" else BAYER4
        h, w = img.shape
        tile = np.tile(b, (h // b.shape[0] + 1, w // b.shape[1] + 1))[:h, :w]
        on = img + (tile - 0.5) * 0.9 > 0.5
    else:
        on = img > 0.5
    m = on[:rows * 4, :cols * 2].reshape(rows, 4, cols, 2)
    bits = (m * BRAILLE_BITS[None, :, None, :]).sum(axis=(1, 3)).astype(np.uint8)
    lut = braille_lut()
    raw = lut[bits.reshape(-1)]  # (rows*cols, 3)
    raw = raw.reshape(rows, cols, 3)
    lines = [r.tobytes() for r in raw]
    return b"\x1b[H" + b"\n".join(lines) + b"\x1b[J"


def render_ramp(img, chars, gamma):
    """Обычный ASCII-рамп: img (rows*2, cols) 0..1 -> по 2 строки в символ."""
    rows2, cols = img.shape
    rows = rows2 // 2
    g = img[:rows * 2].reshape(rows, 2, cols).mean(axis=1) ** gamma
    idx = np.clip((g * len(chars)).astype(np.intp), 0, len(chars) - 1)
    lut = [c.encode("utf-8") for c in chars]
    out = bytearray()
    for r in range(rows):
        row = idx[r]
        for c in row:
            out += lut[c]
        out += b"\n"
    return b"\x1b[H" + bytes(out[:-1]) + b"\x1b[J"


def main():
    ap = argparse.ArgumentParser(description="Видео в терминале чистыми символами (Брайль/ASCII).")
    ap.add_argument("video")
    ap.add_argument("--mode", choices=list(CHARSETS), default="braille",
                    help="braille (по умолчанию), ascii, shades, blocks")
    ap.add_argument("--fps", type=float, help="переопределить fps (иначе берётся из видео)")
    ap.add_argument("--gamma", type=float, default=1.0, help="гамма-коррекция яркости (0.5..2)")
    ap.add_argument("--dither", choices=["bayer8", "bayer4", "off"], default="bayer8",
                    help="дизеринг для брайля (по умолчанию bayer8)")
    ap.add_argument("--cols", type=int, help="ширина сетки в символах (иначе весь терминал)")
    args = ap.parse_args()

    vw, vh, vfps, duration, has_audio = probe(args.video)
    fps = args.fps or vfps

    ts = shutil.get_terminal_size((120, 40))
    cols = args.cols or ts.columns
    rows = ts.lines - 1  # оставить строку на статус

    if args.mode == "braille":
        px_w, px_h = 2, 4
        fw, fh = cols * px_w, rows * px_h
    else:
        px_w, px_h = 1, 2
        fw, fh = cols, rows * px_h
    fw -= fw % 2
    frame_size = fw * fh

    state = {"pos": 0.0}  # позиция с момента последнего запуска потока, сек

    def start_streams(pos):
        # видео: rawvideo в пайп; аудио: ffplay без окна (только звук)
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
        if pos > 0:
            cmd += ["-ss", f"{pos:.3f}"]
        cmd += ["-i", args.video, "-sn", "-an", "-f", "rawvideo",
                "-pix_fmt", "gray", "-vf", f"scale={fw}:{fh}:flags=fast_bilinear",
                "pipe:1"]
        vp = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        ap = None
        if has_audio:
            acmd = ["ffplay", "-hide_banner", "-loglevel", "error",
                    "-nodisp", "-autoexit"]
            if pos > 0:
                acmd += ["-ss", f"{pos:.3f}"]
            ap = subprocess.Popen(acmd + [args.video], stdin=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
        return vp, ap

    proc, aproc = start_streams(0.0)

    # Режим терминала: альтернативный экран + скрытый курсор.
    sys.stdout.buffer.write(b"\x1b[?1049h\x1b[?25l\x1b[H")
    sys.stdout.buffer.flush()

    paused = False
    dt = 1.0 / fps
    try:
        import termios, tty
        tty.setcbreak(sys.stdin.fileno())
        have_tty = True
    except Exception:
        have_tty = False

    import select
    start = time.monotonic()
    nframes = 0
    status = ""
    if has_audio:
        time.sleep(0.15)  # даём ffplay инициализировать звук, чтобы не убегало

    def do_seek(delta):
        nonlocal proc, aproc, start, nframes
        state["pos"] = max(0.0, min(state["pos"] + nframes * dt + delta,
                                    max(duration - 0.5, 0.0)))
        proc.terminate()
        if aproc and aproc.poll() is None:
            aproc.terminate()
        proc, aproc = start_streams(state["pos"])
        if has_audio:
            time.sleep(0.15)
        nframes = 0
        start = time.monotonic()

    try:
        while True:
            # клавиши (не блокируя; os.read — чтобы не мешала буферизация stdin)
            if have_tty:
                r, _, _ = select.select([sys.stdin.fileno()], [], [], 0)
                if r:
                    ch = os.read(sys.stdin.fileno(), 1)
                    if ch in (b"q", b"\x03"):
                        break
                    if ch == b"\x1b":  # стрелки: влево/вправо = -10/+10 сек
                        r2, _, _ = select.select([sys.stdin.fileno()], [], [], 0.05)
                        if r2:
                            seq = os.read(sys.stdin.fileno(), 8)
                            if seq.startswith(b"[D"):
                                do_seek(-10)
                            elif seq.startswith(b"[C"):
                                do_seek(10)
                            else:
                                break  # другая escape-последовательность
                        else:
                            break  # голый Esc = выход
                    elif ch == b" ":
                        paused = not paused
                        if aproc and aproc.poll() is None:
                            aproc.send_signal(signal.SIGSTOP if paused
                                              else signal.SIGCONT)
                        if not paused:
                            start = time.monotonic() - nframes * dt
            if paused:
                time.sleep(0.05)
                continue

            buf = proc.stdout.read(frame_size)
            if len(buf) < frame_size:
                break  # конец видео
            img = np.frombuffer(buf, dtype=np.uint8).reshape(fh, fw).astype(np.float32) / 255.0

            if args.mode == "braille":
                out = render_braille(img, args.gamma, None if args.dither == "off" else args.dither)
            else:
                out = render_ramp(img, CHARSETS[args.mode], args.gamma)

            cur = state["pos"] + nframes / fps
            t = f"{int(cur // 60):02d}:{cur % 60:04.1f}"
            d = f"{int(duration // 60):02d}:{duration % 60:04.1f}" if duration else "??:??"
            audio = " (audio)" if has_audio and aproc and aproc.poll() is None else ""
            status = (f" {args.video}  {args.mode} {cols}x{rows}  {fps:.1f}fps  "
                      f"{t}/{d}{audio}  [space] пауза  [<-/->] ±10s  [q] выход")
            sys.stdout.buffer.write(out + status.encode(errors="replace")[:ts.columns] + b"\x1b[K")
            sys.stdout.buffer.flush()

            # держим темп
            target = start + nframes * dt
            delay = target - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            nframes += 1
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()
        if aproc and aproc.poll() is None:
            aproc.terminate()
        sys.stdout.buffer.write(b"\x1b[?25h\x1b[?1049l")
        sys.stdout.buffer.flush()
        if have_tty:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, termios.tcgetattr(sys.stdin))


if __name__ == "__main__":
    main()
