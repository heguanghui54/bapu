"""Build a model-free desktop package on macOS arm64 or Windows x64."""

from hashlib import file_digest
from importlib import metadata
from pathlib import Path
import os
import platform
import plistlib
import shutil
import subprocess
import sys

from bapu import __version__


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
BUILD = ROOT / "build"


def run(*arguments):
    subprocess.run([str(arg) for arg in arguments], cwd=ROOT, check=True)


def inventory(stage: Path, binary: Path) -> None:
    notices = stage / "Licenses"
    notices.mkdir()
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY.md"):
        shutil.copy2(ROOT / name, notices / name)
    shutil.copytree(ROOT / "licenses", notices / "upstream")
    shutil.copy2(ROOT / "bapu/models.json", notices / "model-manifest.json")

    rows = ["name\tversion\tdeclared_license"]
    for dist in sorted(metadata.distributions(), key=lambda item: item.metadata["Name"].lower()):
        name = dist.metadata["Name"]
        license_name = dist.metadata.get("License-Expression", dist.metadata.get("License", "See upstream documentation"))
        rows.append(f"{name}\t{dist.version}\t{' '.join(license_name.split())[:220]}")
        for path in dist.files or ():
            if not any(marker in path.name.lower() for marker in ("license", "licence", "copying", "notice")):
                continue
            if not any(".dist-info" in part or "licenses" == part.lower() for part in path.parts[:-1]):
                continue
            source = dist.locate_file(path)
            if source.is_file():
                target = notices / name / Path(*path.parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    (notices / "build-distributions.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    paths = []
    for source in sorted(binary.rglob("*")):
        if source.is_symlink():
            paths.append(f"LINK {source.relative_to(stage).as_posix()} -> {os.readlink(source)}")
        elif source.is_file():
            with source.open("rb") as file:
                paths.append(f"{file_digest(file, 'sha256').hexdigest()}  {source.relative_to(stage).as_posix()}")
    (notices / "bundle-sha256.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")


def main():
    system, architecture = platform.system(), platform.machine().lower()
    mac = system == "Darwin" and architecture == "arm64"
    windows = system == "Windows" and architecture in ("amd64", "x86_64")
    if not mac and not windows:
        raise SystemExit("Build on Apple Silicon macOS or Windows x64.")
    slug = "macOS-arm64" if mac else "Windows-x64"
    base = f"Bapu-{__version__}-{slug}"
    arguments = [
        "--noconfirm", "--clean", "--onedir", "--windowed", "--name", "Bapu",
        "--collect-data", "bapu", "--hidden-import", "mido.backends",
        "--exclude-module", "tkinter", "--exclude-module", "matplotlib",
        "--distpath", DIST, "--workpath", BUILD / "pyinstaller", "--specpath", BUILD,
    ]
    if mac:
        arguments += ["--target-arch", "arm64", "--osx-bundle-identifier", "org.bapu.desktop"]
    run(sys.executable, "-m", "PyInstaller", *arguments, ROOT / "bapu" / "__main__.py")
    if mac:
        bundle = DIST / "Bapu.app"
        info = bundle / "Contents" / "Info.plist"
        version_info = plistlib.loads(info.read_bytes())
        version_info.update(CFBundleShortVersionString=__version__, CFBundleVersion=__version__,
                            LSMinimumSystemVersion="14.0")
        info.write_bytes(plistlib.dumps(version_info))
        run("codesign", "--force", "--sign", "-", bundle)
    stage = BUILD / ("stage-" + slug)
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    if mac:
        bundle = stage / "Bapu.app"
        run("ditto", DIST / "Bapu.app", bundle)
        run("codesign", "--verify", "--deep", "--strict", bundle)
        (stage / "Applications").symlink_to("/Applications")
        inventory(stage, bundle)
        archive = DIST / (base + ".dmg")
        run("hdiutil", "create", "-ov", "-format", "UDZO", "-volname", "Bapu", "-srcfolder", stage, archive)
        run("hdiutil", "verify", archive)
    else:
        bundle = stage / "Bapu"
        shutil.copytree(DIST / "Bapu", bundle)
        inventory(stage, bundle)
        archive = Path(shutil.make_archive(str(DIST / base), "zip", stage))

    with archive.open("rb") as file:
        checksum = file_digest(file, "sha256").hexdigest()
    archive.with_name(archive.name + ".sha256").write_text(f"{checksum}  {archive.name}\n", encoding="utf-8")
    print(archive)


if __name__ == "__main__":
    main()
