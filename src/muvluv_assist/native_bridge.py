"""Zero-BepInEx on-demand native bridge attach/detach via RhinesseLoader."""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

INJECTOR_DLL_NAME = "RhinesseInjector.dll"
CORE_DLL_NAME = "RhinesseCore.dll"
NATIVE_PLUGIN_DLL_NAME = "MuvLuvNative.dll"
LUA_BRIDGE_SCRIPT_NAME = "muvluv.lua"
DEFAULT_BRIDGE_URL = "http://127.0.0.1:8766"
DEFAULT_PROCESS_NAME = "muv_luv_girlsgardenx_cl.exe"

_sessions_lock = threading.Lock()
_active_sessions: dict[int, Any] = {}


def _close_session_quietly(sess: Any) -> None:
    if sess is not None and hasattr(sess, "close"):
        try:
            sess.close()
        except Exception:  # noqa: BLE001 - best-effort gateway cleanup
            pass


def close_active_gateway(port: int) -> None:
    """Close and remove any retained out-of-process HTTP gateway session for ``port``."""
    with _sessions_lock:
        sess = _active_sessions.pop(int(port), None)
    _close_session_quietly(sess)


def _close_all_active_gateways() -> None:
    with _sessions_lock:
        sessions = list(_active_sessions.values())
        _active_sessions.clear()
    for sess in sessions:
        _close_session_quietly(sess)


atexit.register(_close_all_active_gateways)


@dataclass(frozen=True)
class NativeAttachResult:
    """Outcome of an on-demand RhinesseLoader attach or detach call."""

    ok: bool
    port: int
    pid: int
    already_attached: bool
    message: str


def parse_bridge_port(bridge_url: str, default: int = 8766) -> int:
    """Extract the TCP port from a localhost bridge URL, returning ``default`` if absent/invalid."""
    raw = (bridge_url or "").strip()
    if not raw:
        return default
    candidate = raw if "://" in raw else f"http://{raw}"
    try:
        parsed = urllib.parse.urlparse(candidate)
        port = parsed.port
    except ValueError:
        return default
    if port is None or port <= 0:
        return default
    return int(port)


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def _artifact_search_dirs(loader_dir: str = "") -> list[Path]:
    candidates: list[Path] = []

    def _add_base(raw_dir: str) -> None:
        cleaned = raw_dir.strip()
        if not cleaned:
            return
        base = Path(cleaned)
        candidates.append(base)
        candidates.append(base / "build" / "bin")

    # 1. Explicit loader_dir
    if loader_dir:
        _add_base(loader_dir)

    # 2. Environment variable RHINESSE_LOADER_DIR
    env_dir = os.environ.get("RHINESSE_LOADER_DIR", "")
    if env_dir:
        _add_base(env_dir)

    # 3. Frozen bundle (sys._MEIPASS, Path(sys.executable).parent)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass))
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent)

    # 4. Sibling repo RhinesseLoader/build/bin relative to repo root / cwd
    resolved_file = Path(__file__).resolve()
    parents = resolved_file.parents
    if len(parents) > 3:
        candidates.append(parents[3] / "RhinesseLoader" / "build" / "bin")
    candidates.append(Path.cwd() / ".." / "RhinesseLoader" / "build" / "bin")
    if len(parents) > 5:
        # Support git worktrees nested under <repo>/.worktrees/<branch>/src/...
        candidates.append(parents[5] / "RhinesseLoader" / "build" / "bin")

    return _dedupe_paths(candidates)


def find_rhinesse_artifacts(loader_dir: str = "") -> tuple[Path | None, Path | None]:
    """Locate ``(RhinesseInjector.dll, MuvLuvNative.dll)`` across configured/sibling paths."""
    injector_path: Path | None = None
    plugin_path: Path | None = None

    for search_dir in _artifact_search_dirs(loader_dir):
        if not search_dir.is_dir():
            continue
        if injector_path is None:
            cand_inj = search_dir / INJECTOR_DLL_NAME
            if cand_inj.is_file():
                injector_path = cand_inj
        if plugin_path is None:
            cand_plug = search_dir / NATIVE_PLUGIN_DLL_NAME
            if cand_plug.is_file():
                plugin_path = cand_plug
        if injector_path is not None and plugin_path is not None:
            break

    return injector_path, plugin_path


def find_rhinesse_lua_bridge(loader_dir: str = "") -> Path | None:
    """Locate ``bridges/muvluv.lua`` across configured, frozen, or sibling paths."""
    candidates: list[Path] = []

    def _add_lua_base(raw_dir: str) -> None:
        cleaned = raw_dir.strip()
        if not cleaned:
            return
        base = Path(cleaned)
        candidates.append(base / "bridges" / LUA_BRIDGE_SCRIPT_NAME)
        candidates.append(base / LUA_BRIDGE_SCRIPT_NAME)
        candidates.append(base / ".." / ".." / "bridges" / LUA_BRIDGE_SCRIPT_NAME)

    if loader_dir:
        _add_lua_base(loader_dir)

    env_dir = os.environ.get("RHINESSE_LOADER_DIR", "")
    if env_dir:
        _add_lua_base(env_dir)

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mei = Path(meipass)
        candidates.append(mei / "bridges" / LUA_BRIDGE_SCRIPT_NAME)
        candidates.append(mei / LUA_BRIDGE_SCRIPT_NAME)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "bridges" / LUA_BRIDGE_SCRIPT_NAME)
        candidates.append(exe_dir / LUA_BRIDGE_SCRIPT_NAME)

    resolved_file = Path(__file__).resolve()
    parents = resolved_file.parents
    if len(parents) > 3:
        candidates.append(parents[3] / "RhinesseLoader" / "bridges" / LUA_BRIDGE_SCRIPT_NAME)
    candidates.append(Path.cwd() / ".." / "RhinesseLoader" / "bridges" / LUA_BRIDGE_SCRIPT_NAME)
    if len(parents) > 5:
        candidates.append(parents[5] / "RhinesseLoader" / "bridges" / LUA_BRIDGE_SCRIPT_NAME)

    for candidate in _dedupe_paths(candidates):
        if candidate.is_file():
            return candidate
    return None


def find_rhinesse_python_root(loader_dir: str = "") -> Path | None:
    """Locate ``RhinesseLoader/python`` containing the ``rhinesse_loader`` package."""
    candidates: list[Path] = []

    def _add_python_base(raw_dir: str) -> None:
        cleaned = raw_dir.strip()
        if not cleaned:
            return
        base = Path(cleaned)
        candidates.append(base / "python")
        candidates.append(base)
        candidates.append(base.parent.parent / "python")

    if loader_dir:
        _add_python_base(loader_dir)

    env_dir = os.environ.get("RHINESSE_LOADER_DIR", "")
    if env_dir:
        _add_python_base(env_dir)

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass))
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent)

    resolved_file = Path(__file__).resolve()
    parents = resolved_file.parents
    if len(parents) > 3:
        candidates.append(parents[3] / "RhinesseLoader" / "python")
    candidates.append(Path.cwd() / ".." / "RhinesseLoader" / "python")
    if len(parents) > 5:
        candidates.append(parents[5] / "RhinesseLoader" / "python")

    for candidate in _dedupe_paths(candidates):
        if (candidate / "rhinesse_loader" / "__init__.py").is_file():
            return candidate
    return None


def is_bridge_healthy(bridge_url: str, timeout_sec: float = 0.5) -> bool:
    """Return ``True`` if ``GET {bridge_url}/health`` responds with ``{"ok": true}``."""
    base = (bridge_url or DEFAULT_BRIDGE_URL).rstrip("/")
    req = urllib.request.Request(
        f"{base}/health",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            payload = json.loads(raw) if raw else {}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False
    return isinstance(payload, dict) and bool(payload.get("ok"))


def _import_rhinesse_client(loader_dir: str = ""):
    try:
        from rhinesse_loader import RhinesseClient

        return RhinesseClient
    except ImportError:
        py_root = find_rhinesse_python_root(loader_dir)
        if py_root is not None and str(py_root) not in sys.path:
            sys.path.insert(0, str(py_root))
        from rhinesse_loader import RhinesseClient

        return RhinesseClient


def ensure_native_bridge_attached(
    *,
    bridge_url: str = DEFAULT_BRIDGE_URL,
    process_name: str = DEFAULT_PROCESS_NAME,
    delivery_mode: str = "manual_map",
    loader_dir: str = "",
    timeout_sec: float = 15.0,
    prefer_lua: bool = True,
) -> NativeAttachResult:
    """Idempotently attach ``muvluv.lua`` (or fallback ``MuvLuvNative.dll``) via ``RhinesseLoader``."""
    port = parse_bridge_port(bridge_url)

    if is_bridge_healthy(bridge_url):
        return NativeAttachResult(
            ok=True,
            port=port,
            pid=0,
            already_attached=True,
            message="Bridge already active.",
        )

    injector_dll, plugin_dll = find_rhinesse_artifacts(loader_dir)
    lua_script = find_rhinesse_lua_bridge(loader_dir) if prefer_lua else None
    missing: list[str] = []
    if injector_dll is None:
        missing.append(INJECTOR_DLL_NAME)
    elif not (injector_dll.parent / CORE_DLL_NAME).is_file():
        missing.append(CORE_DLL_NAME)
    if lua_script is None and plugin_dll is None:
        missing.append(NATIVE_PLUGIN_DLL_NAME)
    if missing:
        return NativeAttachResult(
            ok=False,
            port=port,
            pid=0,
            already_attached=False,
            message=(
                f"Missing RhinesseLoader artifact(s): {', '.join(missing)}. "
                "Direct Bridge replaced legacy BepInEx (MuvLuvBridge.dll) with the "
                "bundled RhinesseLoader native DLLs; download the latest release zip, "
                "set RHINESSE_LOADER_DIR / window.native_loader_dir, or place them in "
                "../RhinesseLoader/build/bin."
            ),
        )

    # Clear any stale retained gateway on this port before starting a fresh one.
    close_active_gateway(port)

    attach_kwargs: dict[str, Any] = {
        "mode": delivery_mode,
        "port": port,
        "start_gateway": True,
        "wipe_headers": (delivery_mode == "manual_map"),
        "timeout": timeout_sec,
        "injector_dll": str(injector_dll),
    }
    if lua_script is not None:
        attach_kwargs["scripts"] = [str(lua_script)]
        bridge_mode = "lua"
    else:
        attach_kwargs["plugins"] = [str(plugin_dll)]
        bridge_mode = "native"

    try:
        client_cls = _import_rhinesse_client(loader_dir)
        sess = client_cls.attach(process_name, **attach_kwargs)
    except Exception as exc:  # noqa: BLE001 - never crash callers
        return NativeAttachResult(
            ok=False,
            port=port,
            pid=0,
            already_attached=False,
            message=str(exc),
        )

    deadline = time.monotonic() + 3.0
    healthy = is_bridge_healthy(bridge_url)
    while not healthy and time.monotonic() < deadline:
        time.sleep(0.1)
        healthy = is_bridge_healthy(bridge_url)

    bound_port = int(getattr(sess, "port", 0) or port)

    if not healthy:
        _close_session_quietly(sess)
        return NativeAttachResult(
            ok=False,
            port=bound_port,
            pid=sess.pid,
            already_attached=sess.already_attached,
            message=(
                f"Attached (pid={sess.pid}, port={bound_port}) but bridge /health "
                "did not become ready within 3s."
            ),
        )

    with _sessions_lock:
        prev = _active_sessions.get(bound_port)
        _active_sessions[bound_port] = sess
    if prev is not None and prev is not sess:
        _close_session_quietly(prev)

    state_label = "already attached" if sess.already_attached else f"attached via {delivery_mode}"
    return NativeAttachResult(
        ok=True,
        port=bound_port,
        pid=sess.pid,
        already_attached=sess.already_attached,
        message=(
            f"Native bridge ({bridge_mode}) {state_label} "
            f"(pid={sess.pid}, port={bound_port})."
        ),
    )


def detach_native_bridge(
    *,
    bridge_url: str = DEFAULT_BRIDGE_URL,
    timeout_sec: float = 3.0,
) -> NativeAttachResult:
    """Request clean self-unmap/unload via ``POST {bridge_url}/core/detach``."""
    port = parse_bridge_port(bridge_url)
    base = (bridge_url or DEFAULT_BRIDGE_URL).rstrip("/")
    req = urllib.request.Request(
        f"{base}/core/detach",
        data=b"{}",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            payload = json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        exc.close()
        return NativeAttachResult(
            ok=False,
            port=port,
            pid=0,
            already_attached=False,
            message=(
                f"Detach failed (HTTP {exc.code}): active bridge may not be a "
                "RhinesseLoader session."
            ),
        )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        close_active_gateway(port)
        return NativeAttachResult(
            ok=False,
            port=port,
            pid=0,
            already_attached=False,
            message=f"Native bridge unreachable at {base}/core/detach: {exc}",
        )

    close_active_gateway(port)
    status = payload.get("status", "detaching") if isinstance(payload, dict) else "detaching"
    return NativeAttachResult(
        ok=True,
        port=port,
        pid=0,
        already_attached=False,
        message=f"Native bridge {status} on port {port}.",
    )
