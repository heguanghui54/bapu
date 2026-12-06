# 第三方组件

扒谱源码按 Apache-2.0 发布。桌面包动态链接 Qt/PySide6、libsndfile 和 FFmpeg 共享库。可使用此仓库源码、锁定依赖及打包脚本重建，并替换相应共享库。各第三方组件仍按其上游许可证提供。构建产物的 `Licenses` 目录记录构建环境包版本、上游许可证文本和实际文件校验值。

| 组件 | 用途 | 条款与源码 |
| --- | --- | --- |
| Qt / PySide6 Essentials / Shiboken（macOS 6.12.1、Windows 6.8.3） | 桌面界面与 PDF | LGPL-3.0 或上游提供的其他选项。[Qt 6.12.1 源码](https://download.qt.io/archive/qt/6.12/6.12.1/single/) · [Qt 6.8.3 源码](https://download.qt.io/archive/qt/6.8/6.8.3/single/) · [PySide6 6.12.1 源码](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.12.1) · [PySide6 6.8.3 源码](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.8.3) · [LGPLv3](https://doc.qt.io/qt-6/lgpl.html) |
| SoundFile 0.13.1 / libsndfile 1.2.2 | MP3、FLAC 与 WAV 解码 | SoundFile 为 BSD-3-Clause。其桌面轮子包含 LGPL-2.1-or-later 共享库。[SoundFile](https://github.com/bastibe/python-soundfile/tree/0.13.1) · [libsndfile 1.2.2 源码](https://github.com/libsndfile/libsndfile/tree/1.2.2) |
| PyAV 16.1.0 / FFmpeg | 从 MP4、M4A 等文件提取音轨 | PyAV 按 BSD-3-Clause 发布，所用 FFmpeg 共享库及依赖依照各自的上游许可证提供。[PyAV 16.1.0 源码及构建配置](https://github.com/PyAV-Org/PyAV/tree/v16.1.0) · [FFmpeg 源码](https://github.com/FFmpeg/FFmpeg) · [FFmpeg 许可选项](https://ffmpeg.org/legal.html) |
| sounddevice 0.5.5 / PortAudio | 音频输出 | MIT · [sounddevice](https://github.com/spatialaudio/python-sounddevice) · [PortAudio](https://github.com/PortAudio/portaudio) |
| ONNX Runtime | 加载 Basic Pitch ONNX 权重 | MIT · [ONNX Runtime](https://github.com/microsoft/onnxruntime/tree/v1.22.1) |
| Beat This! / PyTorch / TorchAudio | 拍点与小节首拍 | MIT / BSD-3-Clause / BSD-2-Clause · [Beat This!](https://github.com/CPJKU/beat_this/tree/v1.1.0) · [PyTorch](https://github.com/pytorch/pytorch/tree/v2.8.0) · [TorchAudio](https://github.com/pytorch/audio/tree/v2.8.0) |
| Demucs 4.0.1 | 六轨分离 | MIT · [Demucs](https://github.com/facebookresearch/demucs/tree/v4.0.1) |
| Music Source Separation Training | MelBandRoFormer 模型定义及注意力实现 | MIT · [内附许可](licenses/MUSIC-SOURCE-SEPARATION-TRAINING-MIT.txt) · [固定版本](https://github.com/ZFTurbo/Music-Source-Separation-Training/tree/84b1eac0887756b4f1a9d7a1ff49105939749ed2/models/bs_roformer) |
| TinySoundFont | 采样音色合成 | MIT · [内附许可](licenses/TINY-SOUNDFONT-MIT.txt) · [固定版本](https://github.com/schellingb/TinySoundFont/tree/a3621a19c6504885cd9583e6e26c35bc954fc8ec) |
| GeneralUser GS 2.0.3 by S. Christian Collins | 内置乐器采样库 | [内附许可](licenses/GENERALUSER-GS.txt) · [固定版本](https://github.com/mrbumpy409/GeneralUser-GS/tree/97049183643d5fc5a9322a69c5b09efb667c6c3a) |
| Meta Steel Guitar、SpeedY | 实录钢弦单弦和上下扫弦触弦声 | CC0 1.0 Universal · [来源、许可与校验值](licenses/ACOUSTIC-STRUM.txt) |
| NumPy / Mido / soxr | 数值运算、MIDI 与重采样 | [NumPy](https://github.com/numpy/numpy) · [Mido](https://github.com/mido/mido) · [python-soxr](https://github.com/dofuuz/python-soxr) · [libsoxr](https://sourceforge.net/projects/soxr/) |
| CPython / PyInstaller | 打包运行时 | [Python 许可证](https://docs.python.org/3/license.html) · [PyInstaller 许可证及例外](https://pyinstaller.org/en/stable/license.html) |

软件单独准备分析和分轨权重。确切的文件、来源、大小、许可和校验值见[模型清单](bapu/models.json)。SheetSage2 与 MERT-v2-FullSong 模型卡标注 CC BY-NC 4.0，实施方案将其用于非商业对照评估。[SheetSage2](https://huggingface.co/m-a-p/SheetSage2) · [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong)
