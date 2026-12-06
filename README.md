# 扒谱 Bapu

扒谱是一个独立运行的开源桌面软件，可将音频转成可试听、编辑和导出的主旋律简谱。支持 MP3、FLAC、WAV/WAVE、MP4/M4A、AAC、AIFF、OGG、Opus、WMA 和 MOV。

## 使用

1. 打开应用，拖入文件或点击「导入音频」。MP4 等容器会提取音轨并保存在工程中。
2. 点击「分析旋律与节拍」可从原始音频生成简谱。也可以先点「分轨…」，选择引擎和分轨方式，再从「音轨」菜单选择任意分轨，点击「生成音轨简谱」。分轨谱面使用原始音频的拍点和小节首拍。
   分轨后点击「播放分轨」，默认同步播放全部音轨。播放时可勾选任意组合，或用「独听当前」只听「音轨」菜单中选定的一轨。「人声＋吉他六线谱」菜单显示当前所选模式，可切换为扫弦、简谱导唱或「人声＋歌词」。播放时可以调节「伴奏音量」。
3. 可从播放位置听到曲末，或选中小节后试听当前音轨和简谱。「播放全曲简谱」旁可选择钢琴、尼龙弦吉他等内置采样音色，可离线播放。可编辑音高、起拍和时值，也可以调整速度、拍号、小节起点和简谱主音。
4. 保存 `.bapu` 项目会一并保留原音、分轨和各自的谱面。MIDI 和简谱 PDF 按当前音轨导出，MIDI 中记录所选乐器的通用 MIDI 音色编号。移动项目时，将旁边的 `.assets` 文件夹与项目放在一起。
5. 「和弦」可从原始混音识别调性和吉他和弦，也可导入 SheetSage2 的原音时间轴 TSV。切到已生成主旋律的音轨，和弦与标准调弦指板图会出现在简谱上方，导出的简谱 PDF 也会显示指板图。图上的 ○ 表示空弦，× 表示不弹，横线表示横按。「谱面跟随播放」让简谱按原音或分轨的当前进度定位。
6. 勾选「显示吉他六线谱」，可在和弦图与主旋律之间查看标准调弦的分解和弦及拍位，并导出含六线谱的 PDF。「吉他试听」可以单独演奏六线谱、与主旋律合奏或试听扫弦。分解和弦使用六线谱标出的弦、品位和拍位，换和弦时优先拨出低音和特征音。扫弦使用实录钢弦和上下刷弦采样。合奏时主旋律更突出，长音持续发声。
7. 可选「歌词 → 导入歌词时间轴」加载 LRC、SRT 或 VTT。带逐字时间的 LRC 辅助转谱区分同音延音和新字起音，播放时高亮当前字。逐行文件按乐句跟随。原音或人声简谱会在起音下排歌词，延音段沿用连音线，未匹配起音的字保留在时间轴位置并带短竖标记。「校准歌词时间」可整体微调歌词，偏移随工程保存。没有时间轴时可直接分析音频。

音频、项目和导出文件均保存在本机。自动谱面为待校对的主旋律草稿，混音可能出现漏音、错音或节奏偏差。

## 共用本机模型

安装包含分析与分轨运行时，权重按使用场景准备。

| 权重 | 文件 | 用途 | 下载大小 |
| --- | --- | --- | --- |
| Basic Pitch ICASSP 2022 | `nmp.onnx` | 音符候选 | 约 0.23 MB |
| Beat This! final0 | `final0.ckpt` 或 `beat_this-final0.ckpt` | 拍点与小节首拍 | 约 81 MB |
| Demucs htdemucs_6s | `5c90dfd2-34c22ccb.th` | 六轨、人声和伴奏、吉他三轨、指定乐器和其余伴奏 | 约 55 MB |
| MelBandRoFormer Kim | `MelBandRoformer.ckpt` | 人声和伴奏 | 约 913 MB |
| SheetSage2 + MERT-v2（Q8_0） | `SheetSage2-Q8_0.gguf`、`MERT-v2-FullSong-Q8_0.gguf` | 和弦与调性识别，非商业评估 | 约 1.01 GB |

程序会检查 Basic Pitch 安装位置、PyTorch / Hugging Face 缓存、原野 Music 模型目录、软件模型缓存和常见下载目录。可在「模型」中添加自定义文件或目录，也可以用 `BAPU_MODEL_DIRS` 配置多个路径，以系统路径分隔符分开。已识别的权重通过 SHA-256 校验后从原位置读取。对缺失权重，可点对应的「下载安装」，后续使用可离线完成。[兼容权重、下载来源和校验值](bapu/models.json)

## 从源码运行或打包

从源码构建需要 Python 3.11 或 3.12，以及 C 编译器。桌面安装包支持 macOS 14 及以上的 Apple Silicon Mac 和 Windows x64。发布构建以 Python 3.11 为基准。

```sh
uv sync --locked --python 3.11 --extra build
uv run --locked python -m bapu
uv run --locked python -m unittest discover -s tests -v
uv run --locked --extra build python scripts/package.py
```

macOS 构建产出拖放安装的 DMG，Windows 构建产出解压即用的 ZIP。工程测试与构建可在 GitHub Actions 运行。源码许可为 [Apache-2.0](LICENSE)，依赖和模型各有适用许可。[第三方组件](THIRD_PARTY.md) · [开发实施方案](实施方案.md)

## 同曲模型对照

非商业评估可使用已有的 `yue-transcribe`、SheetSage2 GGUF 和同档位 MERT-v2-FullSong GGUF。将两份 GGUF 放在同一目录，用相同 MP3 生成基础引擎 MIDI、带原音拍位的 JSON，以及 SheetSage2 ABC，逐段核对人声、器乐、和弦、节拍和小节。[上游 CLI](https://github.com/ServeurpersoCom/yue2.cpp#cli-tools-advanced) · [模型条款](THIRD_PARTY.md)

```sh
uv run --locked python scripts/compare.py --runner /path/to/yue-transcribe \
  --sheetsage /path/to/SheetSage2-Q8_0.gguf --output ./comparison-run song.mp3
```

加入 `--vocal-track /path/to/vocals.flac` 可让两套模型分析同一条完整人声轨。简谱使用原始 MP3 的 Beat This! 拍点和小节线。输出包括两套可打开的扒谱项目、PDF、MIDI，以及 SheetSage2 的原始 ABC 和带秒级时间的音符。

这项对照需要在 [yue2.cpp 固定提交](https://github.com/ServeurpersoCom/yue2.cpp/tree/e646d5228911ae1b81ac2a261115a255848ce85f) 应用 [音符时间导出补丁](scripts/yue2-timed-events.patch)，再构建 `yue-transcribe`。两份 GGUF 权重的授权为 CC BY-NC 4.0，本流程用于非商业对照。

```sh
git apply --unidiff-zero /path/to/bapu/scripts/yue2-timed-events.patch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target yue-transcribe --parallel
```

应用的「从原始混音识别和弦与调性」使用同一个支持 `--harmony-tsv` 与 `--mert` 的程序。首次使用时可选择已构建的 `yue-transcribe`，也可用 `BAPU_SHEETSAGE_RUNNER` 指定路径。两份权重可以从各自原位置加载。独立运行时加入 `--harmony-tsv song.tsv`，即可把生成的时间轴导入同一首歌的工程。

混音的 SheetSage2 ABC 可排成一张吉他和弦与主唱、器乐双声部 PDF。使用本地 [abcjs](https://docs.abcjs.net/) 浏览器脚本和 Chrome。

```sh
uv run --locked python scripts/render_leadsheet.py ./comparison-run/sheetsage2.abc \
  --title "歌曲名" --abcjs /path/to/abcjs-basic-min.js --chrome /path/to/chrome \
  --output ./comparison-run/lead-sheet.pdf
```
