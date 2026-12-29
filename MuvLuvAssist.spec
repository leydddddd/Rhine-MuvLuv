# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building MuvLuvAssist (--onedir Windows GUI bundle)."""

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

_NATIVE_DLL_NAMES = ("RhinesseInjector.dll", "RhinesseCore.dll", "MuvLuvNative.dll")

datas = [
    ("src/muvluv_assist/ui/check.svg", "muvluv_assist/ui"),
    ("src/muvluv_assist/ui/chevron_down.svg", "muvluv_assist/ui"),
    ("src/muvluv_assist/ui/chevron_up.svg", "muvluv_assist/ui"),
    ("src/muvluv_assist/data/master_schema.json", "muvluv_assist/data"),
    ("src/muvluv_assist/data/ui_graph_map.json", "muvluv_assist/data"),
    ("mascot.png", "."),
    ("scripts/setup_local_rdp.ps1", "scripts"),
]
pathex = ["src"]
binaries = []
hiddenimports = [
    "rhinesse_loader",
    "rhinesse_loader.injector",
    "rhinesse_loader.session",
    "rhinesse_loader.cli",
    "rhinesse_loader.gateway",
    "rhinesse_loader.pipe_transport",
    "rhinesse_loader.metadata",
    "rhinesse_loader.preflight",
]

_loader_candidates = []
_env_loader_dir = os.environ.get("RHINESSE_LOADER_DIR", "").strip()
if _env_loader_dir:
    _loader_candidates.append(Path(_env_loader_dir))
_loader_candidates.extend(
    (
        Path("..") / "RhinesseLoader",
        Path("../..") / "RhinesseLoader",
        Path("../../..") / "RhinesseLoader",
    )
)
for _cand in _loader_candidates:
    if not _cand.is_dir():
        continue
    _loader_root = _cand.resolve()
    _bundled_dlls = False
    for _bin_dir in (_loader_root / "build" / "bin", _loader_root):
        if all((_bin_dir / _dll).is_file() for _dll in _NATIVE_DLL_NAMES):
            for _dll in _NATIVE_DLL_NAMES:
                datas.append((str(_bin_dir / _dll), "."))
            _bundled_dlls = True
            break
    _lua_bridge = _loader_root / "bridges" / "muvluv.lua"
    if _lua_bridge.is_file():
        datas.append((str(_lua_bridge), "bridges"))
    _loader_py = _loader_root / "python"
    if _loader_py.is_dir():
        pathex.append(str(_loader_py))
    if _bundled_dlls or _loader_py.is_dir():
        break

for pkg in ("rapidocr", "onnxruntime"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

icon_file = "mascot.png" if Path("mascot.png").is_file() else None

a = Analysis(
    ["src/muvluv_assist/ui/app.py"],
    pathex=pathex,
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MuvLuvAssist",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=icon_file,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="MuvLuvAssist",
)
