"""Print a SheetSage2 mix transcription with chords and both melody voices."""

from argparse import ArgumentParser
from html import escape
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from bapu.project import atomic_write


def guitar_chord(symbol: str, flats: bool) -> str:
    equivalents = {"B#": "C", "C##": "D", "E#": "F", "F##": "G", "G##": "A", "B##": "C#"}
    if flats:
        equivalents.update({"A#": "Bb", "D#": "Eb", "G#": "Ab"})
    return re.sub(r"(^|/)([A-G](?:#{1,2}|b)?)",
                  lambda note: note[1] + equivalents.get(note[2], note[2]), symbol)


def format_abc(raw: str, title: str) -> str:
    if not re.search(r"^V: Vocal\b", raw, re.MULTILINE) or not re.search(r"^V: Ins\b", raw, re.MULTILINE):
        raise ValueError("所选 ABC 缺少 SheetSage2 人声或器乐声部")
    abc = re.sub(r"^T:.*$", lambda _: f"T:{title}", raw, count=1, flags=re.MULTILINE)
    abc = re.sub(r"^V: Vocal clef=.*$", 'V: Vocal clef=treble name="主唱" snm="主唱"',
                 abc, count=1, flags=re.MULTILINE)
    abc = re.sub(r"^V: Ins clef=.*$", 'V: Ins clef=treble name="器乐" snm="器乐"',
                 abc, count=1, flags=re.MULTILINE)
    header, key, music = abc.partition("\nK:")
    if not key:
        raise ValueError("所选 ABC 缺少调号")
    flats = "b" in music.splitlines()[0].strip().split()[0]
    music = re.sub(r'"([^"\n]+)"', lambda match: '"' + guitar_chord(match[1], flats) + '"', music)
    header = header.replace("V: Vocal clef=", "%%score [ Vocal Ins ]\n%%gchordfont Helvetica-Bold 12\nV: Vocal clef=", 1)
    return header + key + music


def render_pdf(abc, title, bundle, chrome, output):
    score = re.sub(r"^T:.*$", "T:", abc, count=1, flags=re.MULTILINE)
    score_json = json.dumps(score, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{escape(title)}</title>
<style>
@page {{ size: A4; margin: 12mm 11mm; }}
body {{ margin: 0; width: 188mm; font-family: -apple-system, "PingFang SC", sans-serif; color: #111827; }}
h1 {{ margin: 0 0 3mm; font-size: 23pt; font-weight: 650; }}
.meta {{ margin: 0; padding-bottom: 6mm; font-size: 10pt; color: #475569; }}
#score > div {{ break-inside: avoid; padding-bottom: 2mm; }}
svg {{ display: block; max-width: 100%; height: auto; }}
</style></head><body>
<header><h1>{escape(title)}</h1>
<p class="meta">吉他和弦 · 主唱与器乐旋律 · SheetSage2 自动识别，待校对</p></header>
<main id="score"></main>
<script src="{bundle.resolve().as_uri()}"></script>
<script>
const score = {score_json};
ABCJS.renderAbc("score", score, {{ oneSvgPerLine: true, staffwidth: 688,
  paddingleft: 3, paddingright: 3, paddingtop: 2, paddingbottom: 3 }});
const layout = document.getElementById("score");
layout.style.height = "auto";
layout.style.overflow = "visible";
</script></body></html>"""
    with TemporaryDirectory(prefix="bapu-leadsheet-") as staging:
        page = Path(staging) / "score.html"
        page.write_text(html, encoding="utf-8")
        pdf = Path(staging) / "score.pdf"
        subprocess.run([
            str(chrome.resolve()), "--headless", "--disable-background-networking", "--disable-sync",
            "--no-pdf-header-footer", f"--user-data-dir={Path(staging) / 'profile'}",
            f"--print-to-pdf={pdf}", page.as_uri(),
        ], check=True, timeout=120)
        content = pdf.read_bytes()
        if not content.startswith(b"%PDF-"):
            raise ValueError("乐谱渲染没有生成有效 PDF")
        atomic_write(output, lambda out: out.write(content))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--abcjs", type=Path, required=True, help="Path to abcjs-basic-min.js")
    parser.add_argument("--chrome", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="PDF output path")
    args = parser.parse_args()
    title = " ".join(args.title.split())
    abc = format_abc(args.source.read_text(encoding="utf-8"), title)
    render_pdf(abc, title, args.abcjs.resolve(strict=True), args.chrome, args.output)
    atomic_write(args.output.with_suffix(".abc"), lambda file: file.write(abc.encode("utf-8")))


if __name__ == "__main__":
    main()
