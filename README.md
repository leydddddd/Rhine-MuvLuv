<div align="center">

### Muv-LuvAssist

---

<div>
    <img alt="Version" src="https://img.shields.io/badge/version-2.18.1-00b4d8?style=flat-square">
    <img alt="Python" src="https://img.shields.io/badge/Python-3.14%2B-3776AB?style=flat-square&logo=python&logoColor=white">
    <img alt="Platform" src="https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6?style=flat-square">
    <a href="https://ko-fi.com/leyddddd"><img alt="Ko-fi" src="https://img.shields.io/badge/Ko--fi-Support%20Me-FF5E5B?style=flat-square&logo=ko-fi&logoColor=white"></a>
</div>
</div>

---

### Features
- **One-Click Daily Routine**: Runs enabled daily tasks in order; Extracurricular tasks, Idle Mining collection, Battle Simulation, Exercises, and Maze Dive. Stops cleanly whenever you press the stop hotkey.
- **Maze Dive**: Handles starting areas (farm current area, lock to a target area, or push progression), auto-skips battles, chooses optimal map paths with low-HP rest safety, picks preferred relics, shops for discounts while keeping an ore reserve, recruits support units, and retries or stops on defeat.
- **Post-Run Tune-up Spender**: Automatically spends earned Ore across Daily, Type Gear, Mining, and Artifacts tabs according to your priority list, handles daily limits and maxed-out upgrades, and remembers progress between runs.
- **Battle Simulation & Exercises**: Clears daily attribute towers and Tactical Exercises with configurable auto-formation, memory equipping, attempt tracking, and defeat retries.
- **Extracurricular & Idle Mining**: Collects finished Volunteer tasks, dispatches new ones, and claims Idle Mining rewards, built-in safeguards for gems spending.
- **Custom Game Speed (`1.0x` – `10.0x`)**: Speed up menus and battle replays.

### Offline Team Builder & Stage Guide
- **Smart Team Recommendations**: Reads the game's local data cache offline to inspect enemy squads, attributes, and targeting patterns, then recommends balanced 6-unit formations tailored to owned roster and team-synergy bonuses.
- **Instant Roster Sync**: Sync your owned units, levels, and rarities directly from the running game in one click (no manual typing required).

---

## Screenshots

<img width="1200" height="750" alt="image" src="https://github.com/user-attachments/assets/d4288bea-2560-4f28-9965-add036e2ccb1" />

---

## Quick Start

### Option 1: Portable Release (Recommended)
1. Download the latest `MuvLuvAssist-vX.X.X-win64.zip` from the **Releases** page and extract it anywhere.
2. Run **`MuvLuvAssist.exe`**.
3. *(Optional, for true background play)* Open **Settings → Direct Bridge Options** and click **Attach Native Bridge** (or **Detach Native Bridge** when done). Direct Bridge attaches on demand with zero BepInEx and zero files written to the game directory; the portable release zip already bundles the required `RhinesseLoader` native DLLs (`RhinesseInjector.dll`, `RhinesseCore.dll`, `MuvLuvNative.dll`, replacing legacy `MuvLuvBridge.dll`). Use **Clean Legacy BepInEx...** only if you need to remove an older BepInEx install.
4. Launch **Muv-Luv Girls Garden X** and start your preferred mode!

### Option 2: Run from Source

**Requirements:** Windows 10 / 11 (64-bit) and Python `3.14+`

```powershell
git clone https://github.com/leydddddd/MuvLuvAssist.git
cd MuvLuvAssist

pip install -r requirements.txt
pip install --no-deps -e .

# Launch the Desktop App
muvluv-assist-ui
```

*(CLI mode is also available via `muvluv-assist --dry-run` or `muvluv-assist --max-runs 0`. Portable release zips bundle `RhinesseInjector.dll`, `RhinesseCore.dll`, and `MuvLuvNative.dll` — replacing legacy `MuvLuvBridge.dll` — whereas running Direct Bridge from source requires those 3 `RhinesseLoader` DLLs in `../RhinesseLoader/build/bin` or configured via `RHINESSE_LOADER_DIR` / `window.native_loader_dir`. To package a portable release zip yourself, run `.\scripts\package_release.ps1 -LoaderBinDir "C:\Path\To\RhinesseLoader\build\bin"`.)*

### Default Hotkeys
- **`F8`** — Pause / Resume
- **`F9`** — Stop cleanly

*(All settings and hotkeys can be customized in the Desktop UI or in [`config.yaml`](config.yaml).)*

---

## Milestones & Roadmap

- [x] **Full Live Account Sync**
- [x] **Smart Maze Relic & Tune-Up Advisor**
- [ ] **Team Builder for Every Mode**
- [ ] **Resource & Upgrade Planner**
- [ ] **Expanded One-Click Daily Routine**
- [ ] **Post-Battle Performance Breakdown**

---

## Acknowledgements

Built with the help of great open-source projects:

- [PySide6](https://doc.qt.io/qtforpython-6/) — Desktop interface
- [RapidOCR](https://github.com/RapidAI/RapidOCR) & [OpenCV](https://opencv.org/) — Screen and text recognition
- [BepInEx](https://github.com/BepInEx/BepInEx) — Legacy plugin framework (optional cleanup compatibility for older installs; Direct Bridge now uses zero-BepInEx `RhinesseLoader`)
- [PyYAML](https://pyyaml.org/), [Rich](https://github.com/Textualize/rich), [msgpack](https://github.com/msgpack/msgpack-python), and [lz4](https://github.com/python-lz4/python-lz4)

---

## Disclaimer

This project is open-source and intended for personal and educational use only. Everything runs locally on your machine. You are responsible for complying with the game's Terms of Service and assume all risks associated with using automation tools or plugins.

---

If you find this project helpful, feel free to leave a ⭐ Star on GitHub, report bugs in Issues, or open a pull request!
