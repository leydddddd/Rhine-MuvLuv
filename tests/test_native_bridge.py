"""Unit tests for zero-BepInEx RhinesseLoader native bridge attach/detach and config."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import types
import urllib.error

import pytest

from muvluv_assist import native_bridge
from muvluv_assist.config import (
    VALID_NATIVE_DELIVERY_MODES,
    AppConfig,
    WindowConfig,
    load_config,
    save_config,
    validate_config,
)
from muvluv_assist.native_bridge import (
    CORE_DLL_NAME,
    INJECTOR_DLL_NAME,
    LUA_BRIDGE_SCRIPT_NAME,
    NATIVE_PLUGIN_DLL_NAME,
    NativeAttachResult,
    close_active_gateway,
    detach_native_bridge,
    ensure_native_bridge_attached,
    find_rhinesse_artifacts,
    find_rhinesse_lua_bridge,
    find_rhinesse_python_root,
    is_bridge_healthy,
    parse_bridge_port,
)


@pytest.fixture(autouse=True)
def _reset_active_sessions():
    native_bridge._close_all_active_gateways()
    yield
    native_bridge._close_all_active_gateways()


def _touch(path: Path, data: bytes = b"stub") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class _FakeHttpResponse:
    def __init__(self, payload: dict | str, status: int = 200) -> None:
        self._body = (
            payload.encode("utf-8")
            if isinstance(payload, str)
            else json.dumps(payload).encode("utf-8")
        )
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def test_parse_bridge_port_variants():
    assert parse_bridge_port("http://127.0.0.1:8766") == 8766
    assert parse_bridge_port("http://localhost:9123/health") == 9123
    assert parse_bridge_port("127.0.0.1:8888") == 8888
    assert parse_bridge_port("http://127.0.0.1") == 8766
    assert parse_bridge_port("http://127.0.0.1:invalid", default=9000) == 9000
    assert parse_bridge_port("", default=7777) == 7777


def test_find_rhinesse_artifacts_explicit_env_frozen_and_sibling(tmp_path: Path, monkeypatch):
    # Isolate __file__, cwd, and env so host sibling RhinesseLoader doesn't interfere.
    isolated_repo = tmp_path / "workspace" / "RhineMuvLuv"
    fake_file = isolated_repo / "src" / "muvluv_assist" / "native_bridge.py"
    _touch(fake_file, b"")
    monkeypatch.setattr(native_bridge, "__file__", str(fake_file))
    monkeypatch.chdir(isolated_repo)
    monkeypatch.delenv("RHINESSE_LOADER_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)

    assert find_rhinesse_artifacts() == (None, None)

    # 4. Sibling RhinesseLoader/build/bin
    sibling_bin = tmp_path / "workspace" / "RhinesseLoader" / "build" / "bin"
    sib_inj = _touch(sibling_bin / INJECTOR_DLL_NAME)
    sib_plug = _touch(sibling_bin / NATIVE_PLUGIN_DLL_NAME)
    assert find_rhinesse_artifacts() == (sib_inj.resolve(), sib_plug.resolve())

    # 3. Frozen bundle (_MEIPASS then sys.executable parent)
    meipass_dir = tmp_path / "meipass"
    exe_dir = tmp_path / "exe_dir"
    fake_exe = _touch(exe_dir / "MuvLuvAssist.exe")
    exe_inj = _touch(exe_dir / INJECTOR_DLL_NAME)
    exe_plug = _touch(exe_dir / NATIVE_PLUGIN_DLL_NAME)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    assert find_rhinesse_artifacts() == (exe_inj.resolve(), exe_plug.resolve())

    mei_inj = _touch(meipass_dir / INJECTOR_DLL_NAME)
    mei_plug = _touch(meipass_dir / NATIVE_PLUGIN_DLL_NAME)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass_dir), raising=False)
    assert find_rhinesse_artifacts() == (mei_inj.resolve(), mei_plug.resolve())

    # 2. Env var RHINESSE_LOADER_DIR (both <dir> and <dir>/build/bin)
    env_root = tmp_path / "env_loader"
    env_inj = _touch(env_root / "build" / "bin" / INJECTOR_DLL_NAME)
    env_plug = _touch(env_root / "build" / "bin" / NATIVE_PLUGIN_DLL_NAME)
    monkeypatch.setenv("RHINESSE_LOADER_DIR", str(env_root))
    assert find_rhinesse_artifacts() == (env_inj.resolve(), env_plug.resolve())

    # 1. Explicit loader_dir overrides everything
    exp_root = tmp_path / "explicit_loader"
    exp_inj = _touch(exp_root / INJECTOR_DLL_NAME)
    exp_plug = _touch(exp_root / NATIVE_PLUGIN_DLL_NAME)
    assert find_rhinesse_artifacts(str(exp_root)) == (exp_inj.resolve(), exp_plug.resolve())


def test_find_rhinesse_python_root_explicit_env_and_sibling(tmp_path: Path, monkeypatch):
    isolated_repo = tmp_path / "ws" / "RhineMuvLuv"
    fake_file = isolated_repo / "src" / "muvluv_assist" / "native_bridge.py"
    _touch(fake_file, b"")
    monkeypatch.setattr(native_bridge, "__file__", str(fake_file))
    monkeypatch.chdir(isolated_repo)
    monkeypatch.delenv("RHINESSE_LOADER_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)

    assert find_rhinesse_python_root() is None

    sib_py = tmp_path / "ws" / "RhinesseLoader" / "python"
    _touch(sib_py / "rhinesse_loader" / "__init__.py", b"")
    assert find_rhinesse_python_root() == sib_py.resolve()

    env_py = tmp_path / "env_loader" / "python"
    _touch(env_py / "rhinesse_loader" / "__init__.py", b"")
    monkeypatch.setenv("RHINESSE_LOADER_DIR", str(tmp_path / "env_loader"))
    assert find_rhinesse_python_root() == env_py.resolve()

    exp_py = tmp_path / "exp_loader" / "python"
    _touch(exp_py / "rhinesse_loader" / "__init__.py", b"")
    assert find_rhinesse_python_root(str(tmp_path / "exp_loader")) == exp_py.resolve()


def test_find_rhinesse_lua_bridge_explicit_env_frozen_and_sibling(tmp_path: Path, monkeypatch):
    isolated_repo = tmp_path / "ws" / "RhineMuvLuv"
    fake_file = isolated_repo / "src" / "muvluv_assist" / "native_bridge.py"
    _touch(fake_file, b"")
    monkeypatch.setattr(native_bridge, "__file__", str(fake_file))
    monkeypatch.chdir(isolated_repo)
    monkeypatch.delenv("RHINESSE_LOADER_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)

    assert find_rhinesse_lua_bridge() is None

    # 4a. Sibling RhinesseLoader/bridges/muvluv.lua from normal repo
    sib_lua = _touch(tmp_path / "ws" / "RhinesseLoader" / "bridges" / LUA_BRIDGE_SCRIPT_NAME, b"-- lua")
    assert find_rhinesse_lua_bridge() == sib_lua.resolve()

    # 4b. Sibling RhinesseLoader/bridges/muvluv.lua from .worktrees/<branch>
    wt_file = isolated_repo / ".worktrees" / "v3-lua-gateway" / "src" / "muvluv_assist" / "native_bridge.py"
    _touch(wt_file, b"")
    monkeypatch.setattr(native_bridge, "__file__", str(wt_file))
    monkeypatch.chdir(isolated_repo / ".worktrees" / "v3-lua-gateway")
    assert find_rhinesse_lua_bridge() == sib_lua.resolve()

    # 3. Frozen bundle (_MEIPASS and exe_dir, both bridges/ and flat)
    exe_dir = tmp_path / "exe_dir"
    fake_exe = _touch(exe_dir / "MuvLuvAssist.exe")
    exe_lua = _touch(exe_dir / "bridges" / LUA_BRIDGE_SCRIPT_NAME, b"-- exe")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    assert find_rhinesse_lua_bridge() == exe_lua.resolve()

    mei_dir = tmp_path / "meipass"
    mei_lua = _touch(mei_dir / LUA_BRIDGE_SCRIPT_NAME, b"-- mei")
    monkeypatch.setattr(sys, "_MEIPASS", str(mei_dir), raising=False)
    assert find_rhinesse_lua_bridge() == mei_lua.resolve()

    mei_bridges_lua = _touch(mei_dir / "bridges" / LUA_BRIDGE_SCRIPT_NAME, b"-- mei-bridges")
    assert find_rhinesse_lua_bridge() == mei_bridges_lua.resolve()

    # 2. Env var RHINESSE_LOADER_DIR (<dir>/../../bridges/muvluv.lua and <dir>/bridges/muvluv.lua)
    env_root = tmp_path / "env_loader"
    env_bin = env_root / "build" / "bin"
    env_bin.mkdir(parents=True, exist_ok=True)
    env_lua = _touch(env_root / "bridges" / LUA_BRIDGE_SCRIPT_NAME, b"-- env")
    monkeypatch.setenv("RHINESSE_LOADER_DIR", str(env_bin))
    assert find_rhinesse_lua_bridge() == env_lua.resolve()

    # 1. Explicit loader_dir overrides everything
    exp_root = tmp_path / "exp_loader"
    exp_lua = _touch(exp_root / LUA_BRIDGE_SCRIPT_NAME, b"-- exp")
    assert find_rhinesse_lua_bridge(str(exp_root)) == exp_lua.resolve()


def test_is_bridge_healthy_variants(monkeypatch):
    seen_urls: list[str] = []

    def fake_ok(req, timeout=0.5):
        seen_urls.append(req.full_url)
        return _FakeHttpResponse({"ok": True})

    monkeypatch.setattr(native_bridge.urllib.request, "urlopen", fake_ok)
    assert is_bridge_healthy("http://127.0.0.1:8766/") is True
    assert seen_urls == ["http://127.0.0.1:8766/health"]

    monkeypatch.setattr(
        native_bridge.urllib.request,
        "urlopen",
        lambda _req, timeout=0.5: _FakeHttpResponse({"ok": False}),
    )
    assert is_bridge_healthy("http://127.0.0.1:8766") is False

    monkeypatch.setattr(
        native_bridge.urllib.request,
        "urlopen",
        lambda _req, timeout=0.5: _FakeHttpResponse("not-json"),
    )
    assert is_bridge_healthy("http://127.0.0.1:8766") is False

    def fake_err(_req, timeout=0.5):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(native_bridge.urllib.request, "urlopen", fake_err)
    assert is_bridge_healthy("http://127.0.0.1:8766") is False


def test_ensure_native_bridge_attached_fast_path(monkeypatch):
    monkeypatch.setattr(native_bridge, "is_bridge_healthy", lambda _url: True)
    called = False

    def _boom(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("Should not locate artifacts on fast path")

    monkeypatch.setattr(native_bridge, "find_rhinesse_artifacts", _boom)
    res = ensure_native_bridge_attached(bridge_url="http://127.0.0.1:8799")
    assert res == NativeAttachResult(
        ok=True,
        port=8799,
        pid=0,
        already_attached=True,
        message="Bridge already active.",
    )
    assert called is False


@pytest.mark.parametrize("delivery_mode", ["manual_map", "standard"])
def test_ensure_native_bridge_attached_fresh_modes(
    tmp_path: Path, monkeypatch, delivery_mode: str
):
    inj = _touch(tmp_path / INJECTOR_DLL_NAME)
    _touch(tmp_path / CORE_DLL_NAME)
    plug = _touch(tmp_path / NATIVE_PLUGIN_DLL_NAME)
    monkeypatch.setattr(native_bridge, "find_rhinesse_artifacts", lambda _dir="": (inj, plug))
    monkeypatch.setattr(native_bridge, "find_rhinesse_lua_bridge", lambda _dir="": None)

    health_checks = {"count": 0}

    def fake_health(_url: str) -> bool:
        health_checks["count"] += 1
        # False on initial check, False on 1st poll, True on 2nd poll
        return health_checks["count"] >= 3

    monkeypatch.setattr(native_bridge, "is_bridge_healthy", fake_health)
    monkeypatch.setattr(native_bridge.time, "sleep", lambda _s: None)

    attach_calls: list[tuple[tuple, dict]] = []

    class FakeSession:
        port = 8766
        pid = 4242
        already_attached = False

        def close(self):
            pass

    class FakeRhinesseClient:
        @classmethod
        def attach(cls, *args, **kwargs):
            attach_calls.append((args, kwargs))
            return FakeSession()

    fake_mod = types.ModuleType("rhinesse_loader")
    fake_mod.RhinesseClient = FakeRhinesseClient
    monkeypatch.setitem(sys.modules, "rhinesse_loader", fake_mod)

    res = ensure_native_bridge_attached(
        bridge_url="http://127.0.0.1:8766",
        process_name="game.exe",
        delivery_mode=delivery_mode,
        timeout_sec=12.0,
    )
    assert res.ok is True
    assert res.port == 8766
    assert res.pid == 4242
    assert res.already_attached is False
    assert f"attached via {delivery_mode}" in res.message
    assert "(native)" in res.message
    assert len(attach_calls) == 1
    args, kwargs = attach_calls[0]
    assert args == ("game.exe",)
    assert kwargs["mode"] == delivery_mode
    assert kwargs["port"] == 8766
    assert kwargs["start_gateway"] is True
    assert kwargs["plugins"] == [str(plug)]
    assert "scripts" not in kwargs
    assert kwargs["wipe_headers"] is (delivery_mode == "manual_map")
    assert kwargs["timeout"] == 12.0
    assert kwargs["injector_dll"] == str(inj)


def test_ensure_native_bridge_attached_prefers_lua_and_retains_session(
    tmp_path: Path, monkeypatch
):
    inj = _touch(tmp_path / INJECTOR_DLL_NAME)
    _touch(tmp_path / CORE_DLL_NAME)
    lua_path = _touch(tmp_path / "bridges" / LUA_BRIDGE_SCRIPT_NAME, b"-- muvluv")
    # No MuvLuvNative.dll required when muvluv.lua is present!
    monkeypatch.setattr(native_bridge, "find_rhinesse_artifacts", lambda _dir="": (inj, None))
    monkeypatch.setattr(native_bridge, "find_rhinesse_lua_bridge", lambda _dir="": lua_path)

    events: list[str] = []

    class StaleSession:
        def close(self):
            events.append("stale_closed")

    native_bridge._active_sessions[8766] = StaleSession()

    health_checks = {"count": 0}

    def fake_health(_url: str) -> bool:
        health_checks["count"] += 1
        return health_checks["count"] >= 2

    monkeypatch.setattr(native_bridge, "is_bridge_healthy", fake_health)
    monkeypatch.setattr(native_bridge.time, "sleep", lambda _s: None)

    attach_calls: list[tuple[tuple, dict]] = []

    class NewSession:
        port = 8766
        pid = 5150
        already_attached = False

        def close(self):
            events.append("new_closed")

    new_session = NewSession()

    class FakeRhinesseClient:
        @classmethod
        def attach(cls, *args, **kwargs):
            events.append("attach_called")
            attach_calls.append((args, kwargs))
            return new_session

    fake_mod = types.ModuleType("rhinesse_loader")
    fake_mod.RhinesseClient = FakeRhinesseClient
    monkeypatch.setitem(sys.modules, "rhinesse_loader", fake_mod)

    res = ensure_native_bridge_attached(
        bridge_url="http://127.0.0.1:8766",
        process_name="game.exe",
    )
    assert res.ok is True
    assert res.port == 8766
    assert res.pid == 5150
    assert "(lua)" in res.message
    assert "attached via manual_map" in res.message
    assert events == ["stale_closed", "attach_called"]
    assert native_bridge._active_sessions[8766] is new_session

    _, kwargs = attach_calls[0]
    assert kwargs["start_gateway"] is True
    assert kwargs["scripts"] == [str(lua_path)]
    assert "plugins" not in kwargs

    # prefer_lua=False skips muvluv.lua and requires/uses MuvLuvNative.dll
    plug = _touch(tmp_path / NATIVE_PLUGIN_DLL_NAME)
    monkeypatch.setattr(native_bridge, "find_rhinesse_artifacts", lambda _dir="": (inj, plug))
    health_checks["count"] = 0
    res_native = ensure_native_bridge_attached(
        bridge_url="http://127.0.0.1:8766",
        process_name="game.exe",
        prefer_lua=False,
    )
    assert res_native.ok is True
    assert "(native)" in res_native.message
    assert events == ["stale_closed", "attach_called", "new_closed", "attach_called"]


def test_ensure_native_bridge_attached_health_timeout_closes_session(
    tmp_path: Path, monkeypatch
):
    inj = _touch(tmp_path / INJECTOR_DLL_NAME)
    _touch(tmp_path / CORE_DLL_NAME)
    lua_path = _touch(tmp_path / "bridges" / LUA_BRIDGE_SCRIPT_NAME, b"-- muvluv")
    monkeypatch.setattr(native_bridge, "find_rhinesse_artifacts", lambda _dir="": (inj, None))
    monkeypatch.setattr(native_bridge, "find_rhinesse_lua_bridge", lambda _dir="": lua_path)
    monkeypatch.setattr(native_bridge, "is_bridge_healthy", lambda _url: False)
    monkeypatch.setattr(native_bridge.time, "sleep", lambda _s: None)

    ticks = iter([0.0, 0.5, 4.0])
    monkeypatch.setattr(native_bridge.time, "monotonic", lambda: next(ticks, 10.0))

    closed = {"count": 0}

    class FailingHealthSession:
        port = 8766
        pid = 9001
        already_attached = False

        def close(self):
            closed["count"] += 1

    class FakeRhinesseClient:
        @classmethod
        def attach(cls, *_args, **_kwargs):
            return FailingHealthSession()

    fake_mod = types.ModuleType("rhinesse_loader")
    fake_mod.RhinesseClient = FakeRhinesseClient
    monkeypatch.setitem(sys.modules, "rhinesse_loader", fake_mod)

    res = ensure_native_bridge_attached(bridge_url="http://127.0.0.1:8766")
    assert res.ok is False
    assert "did not become ready within 3s" in res.message
    assert closed["count"] == 1
    assert 8766 not in native_bridge._active_sessions


def test_ensure_native_bridge_attached_missing_dlls_and_error(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(native_bridge, "is_bridge_healthy", lambda _url: False)
    monkeypatch.setattr(native_bridge, "find_rhinesse_lua_bridge", lambda _dir="": None)
    inj = _touch(tmp_path / INJECTOR_DLL_NAME)
    monkeypatch.setattr(native_bridge, "find_rhinesse_artifacts", lambda _dir="": (inj, None))

    res_missing = ensure_native_bridge_attached()
    assert res_missing.ok is False
    assert res_missing.message.startswith("Missing RhinesseLoader artifact(s):")
    assert NATIVE_PLUGIN_DLL_NAME in res_missing.message
    assert "MuvLuvBridge.dll" in res_missing.message
    assert "RHINESSE_LOADER_DIR" in res_missing.message
    assert "window.native_loader_dir" in res_missing.message
    assert "../RhinesseLoader/build/bin" in res_missing.message

    plug = _touch(tmp_path / NATIVE_PLUGIN_DLL_NAME)
    monkeypatch.setattr(native_bridge, "find_rhinesse_artifacts", lambda _dir="": (inj, plug))

    res_missing_core = ensure_native_bridge_attached()
    assert res_missing_core.ok is False
    assert res_missing_core.message.startswith("Missing RhinesseLoader artifact(s):")
    assert CORE_DLL_NAME in res_missing_core.message

    _touch(tmp_path / CORE_DLL_NAME)

    class FailingClient:
        @classmethod
        def attach(cls, *_args, **_kwargs):
            raise RuntimeError("Target process not found")

    fake_mod = types.ModuleType("rhinesse_loader")
    fake_mod.RhinesseClient = FailingClient
    monkeypatch.setitem(sys.modules, "rhinesse_loader", fake_mod)

    res_err = ensure_native_bridge_attached()
    assert res_err.ok is False
    assert res_err.pid == 0
    assert "Target process not found" in res_err.message


def test_detach_native_bridge_success_http_error_and_unreachable(monkeypatch):
    seen: list[tuple[str, str, bytes]] = []

    def fake_ok(req, timeout=3.0):
        seen.append((req.get_method(), req.full_url, req.data))
        return _FakeHttpResponse({"status": "detaching"})

    monkeypatch.setattr(native_bridge.urllib.request, "urlopen", fake_ok)
    res_ok = detach_native_bridge(bridge_url="http://127.0.0.1:8766/")
    assert res_ok.ok is True
    assert res_ok.port == 8766
    assert "detaching" in res_ok.message.lower()
    assert seen == [("POST", "http://127.0.0.1:8766/core/detach", b"{}")]

    def fake_http_err(req, timeout=3.0):
        raise urllib.error.HTTPError(
            req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b"")
        )

    monkeypatch.setattr(native_bridge.urllib.request, "urlopen", fake_http_err)
    res_http = detach_native_bridge()
    assert res_http.ok is False
    assert "404" in res_http.message

    def fake_url_err(_req, timeout=3.0):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(native_bridge.urllib.request, "urlopen", fake_url_err)
    res_conn = detach_native_bridge()
    assert res_conn.ok is False
    assert "unreachable" in res_conn.message.lower()


def test_detach_native_bridge_closes_retained_gateway_and_atexit(monkeypatch):
    events: list[str] = []

    class TrackedSession:
        def __init__(self, label: str, fail_close: bool = False) -> None:
            self.label = label
            self.fail_close = fail_close

        def close(self) -> None:
            events.append(f"close:{self.label}")
            if self.fail_close:
                raise RuntimeError("boom")

    native_bridge._active_sessions[8766] = TrackedSession("s1")
    monkeypatch.setattr(
        native_bridge.urllib.request,
        "urlopen",
        lambda _req, timeout=3.0: _FakeHttpResponse({"status": "detaching"}),
    )
    res_ok = detach_native_bridge(bridge_url="http://127.0.0.1:8766")
    assert res_ok.ok is True
    assert events == ["close:s1"]
    assert 8766 not in native_bridge._active_sessions

    # Unreachable detach also cleans up a stale session safely (and swallows close() errors)
    native_bridge._active_sessions[8766] = TrackedSession("s2", fail_close=True)

    def fake_url_err(_req, timeout=3.0):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(native_bridge.urllib.request, "urlopen", fake_url_err)
    res_err = detach_native_bridge(bridge_url="http://127.0.0.1:8766")
    assert res_err.ok is False
    assert events == ["close:s1", "close:s2"]
    assert 8766 not in native_bridge._active_sessions

    # close_active_gateway and atexit cleanup
    native_bridge._active_sessions[8770] = TrackedSession("s3")
    native_bridge._active_sessions[8771] = TrackedSession("s4", fail_close=True)
    close_active_gateway(8770)
    assert 8770 not in native_bridge._active_sessions
    native_bridge._close_all_active_gateways()
    assert native_bridge._active_sessions == {}
    assert events == ["close:s1", "close:s2", "close:s3", "close:s4"]


def test_window_config_native_bridge_roundtrip_and_validation(tmp_path: Path):
    assert VALID_NATIVE_DELIVERY_MODES == ("manual_map", "standard")
    defaults = AppConfig()
    assert defaults.window.native_attach is True
    assert defaults.window.native_delivery_mode == "manual_map"
    assert defaults.window.native_loader_dir == ""

    defaults.window.native_attach = False
    defaults.window.native_delivery_mode = "standard"
    defaults.window.native_loader_dir = "D:/Tools/RhinesseLoader"

    cfg_path = tmp_path / "config.yaml"
    save_config(defaults, cfg_path)
    reloaded = load_config(cfg_path)
    assert reloaded.window.native_attach is False
    assert reloaded.window.native_delivery_mode == "standard"
    assert reloaded.window.native_loader_dir == "D:/Tools/RhinesseLoader"

    bad = AppConfig(window=WindowConfig(native_delivery_mode="reflective"))
    with pytest.raises(ValueError, match="native_delivery_mode"):
        validate_config(bad)


def test_ui_native_bridge_buttons_and_cli_auto_attach(tmp_path: Path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from muvluv_assist import cli
    from muvluv_assist.ui.app import MainWindow

    app = QApplication.instance() or QApplication([])
    cfg_path = tmp_path / "config.yaml"
    cfg = AppConfig(window=WindowConfig(execution_mode="direct_bridge", native_attach=True))
    save_config(cfg, cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        assert hasattr(win, "bridge_attach_native_btn")
        assert hasattr(win, "bridge_detach_native_btn")
        assert hasattr(win, "bridge_native_help_badge")
        assert win.bridge_attach_native_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert win.bridge_detach_native_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert win.bridge_uninstall_plugin_btn.text() == "Clean Legacy BepInEx..."
        assert not hasattr(win, "bridge_install_plugin_btn")

        info_msgs: list[str] = []
        monkeypatch.setattr(
            "muvluv_assist.ui.app.QMessageBox.information",
            lambda _p, _t, txt: info_msgs.append(txt),
        )
        monkeypatch.setattr(
            "muvluv_assist.ui.app.ensure_native_bridge_attached",
            lambda **_kw: NativeAttachResult(
                ok=True, port=8766, pid=111, already_attached=False, message="Attached OK"
            ),
        )
        monkeypatch.setattr(
            "muvluv_assist.ui.app.detach_native_bridge",
            lambda **_kw: NativeAttachResult(
                ok=True, port=8766, pid=0, already_attached=False, message="Detached OK"
            ),
        )
        win.bridge_attach_native_btn.click()
        win.bridge_detach_native_btn.click()
        assert info_msgs == ["Attached OK", "Detached OK"]
        bridge_log = (tmp_path / "logs" / "status.log").read_text(encoding="utf-8")
        assert "[NativeBridge] Attached OK" in bridge_log
        assert "[NativeBridge] Detached OK" in bridge_log
    finally:
        win.close()
        app.processEvents()

    # Verify cli.main auto-attaches and wires DirectBridgeInputController
    attached_in_cli: list[dict] = []
    bridge_inits: list[dict] = []

    class StubWindowCtrl:
        def __init__(self, _wcfg):
            pass

        def wake_and_send_back(self):
            pass

    class StubBridgeCtrl:
        def __init__(self, *args, **kwargs):
            bridge_inits.append(kwargs)

        def apply_battle_config(self, *_args):
            pass

    class StubRunner:
        def __init__(self, _cfg, _w, input_ctrl, _ocr, _logger):
            assert isinstance(input_ctrl, StubBridgeCtrl)

        def run_loop(self, max_steps=None):
            pass

    monkeypatch.setattr(cli, "GameWindowController", StubWindowCtrl)
    monkeypatch.setattr(cli, "OcrEngine", lambda: object())
    monkeypatch.setattr(cli, "DirectBridgeInputController", StubBridgeCtrl)
    monkeypatch.setattr(cli, "MazeRunner", StubRunner)
    monkeypatch.setattr(
        cli,
        "ensure_native_bridge_attached",
        lambda **kw: (
            attached_in_cli.append(kw)
            or NativeAttachResult(
                ok=True, port=8766, pid=222, already_attached=False, message="CLI OK"
            )
        ),
    )

    rc = cli.main(["--config", str(cfg_path), "--log-dir", str(tmp_path / "cli_logs")])
    assert rc == 0
    assert len(attached_in_cli) == 1
    assert len(bridge_inits) == 1
