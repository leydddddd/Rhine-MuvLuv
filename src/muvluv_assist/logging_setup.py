"""Dual status/debug logger, rich live panel display, and stall frame saver."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re

from PIL import Image
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_-]+")


class AssistLogger:
    """Coordinates status.log, rotating debug.log, rich terminal output, and stall PNG dumps."""

    def __init__(
        self,
        log_dir: Path,
        verbose: bool = False,
        *,
        on_status: Callable[[str], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_debug: Callable[[str], None] | None = None,
        on_panel: Callable[[str], None] | None = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.stalls_dir = self.log_dir / "stalls"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.stalls_dir.mkdir(parents=True, exist_ok=True)

        self.verbose = verbose
        self.console = Console()
        self._last_panel_text: str | None = None
        self._on_status = on_status
        self._on_warning = on_warning
        self._on_error = on_error
        self._on_debug = on_debug
        self._on_panel = on_panel

        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

        self._status_logger = logging.getLogger(f"muvluv_assist.status.{id(self)}")
        self._status_logger.setLevel(logging.INFO)
        self._status_logger.propagate = False
        self._status_handler = RotatingFileHandler(
            self.log_dir / "status.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        self._status_handler.setLevel(logging.INFO)
        self._status_handler.setFormatter(formatter)
        self._status_logger.addHandler(self._status_handler)

        self._debug_logger = logging.getLogger(f"muvluv_assist.debug.{id(self)}")
        self._debug_logger.setLevel(logging.DEBUG)
        self._debug_logger.propagate = False
        self._debug_handler = RotatingFileHandler(
            self.log_dir / "debug.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        self._debug_handler.setLevel(logging.DEBUG)
        self._debug_handler.setFormatter(formatter)
        self._debug_logger.addHandler(self._debug_handler)

    def status(self, msg: str) -> None:
        """Record a user-facing milestone to status.log, debug.log, and the terminal."""
        self._status_logger.info(msg)
        self._debug_logger.info(msg)
        self.console.print(f"[bold cyan][INFO][/bold cyan] {escape(msg)}")
        if self._on_status is not None:
            self._on_status(msg)

    def warning(self, msg: str) -> None:
        """Record a warning to status.log, debug.log, and the terminal."""
        self._status_logger.warning(msg)
        self._debug_logger.warning(msg)
        self.console.print(f"[bold yellow][WARN][/bold yellow] {escape(msg)}")
        callback = self._on_warning if self._on_warning is not None else self._on_status
        if callback is not None:
            callback(msg)

    def error(self, msg: str) -> None:
        """Record an error to status.log, debug.log, and the terminal."""
        self._status_logger.error(msg)
        self._debug_logger.error(msg)
        self.console.print(f"[bold red][ERROR][/bold red] {escape(msg)}")
        callback = self._on_error if self._on_error is not None else self._on_status
        if callback is not None:
            callback(msg)

    def debug(self, msg: str) -> None:
        """Record low-level diagnostic details to debug.log (and console when verbose)."""
        self._debug_logger.debug(msg)
        if self.verbose:
            self.console.print(f"[dim][DEBUG] {escape(msg)}[/dim]")
        if self._on_debug is not None:
            self._on_debug(msg)

    def update_panel(
        self,
        run_num: int,
        area: str,
        progress: str,
        ore: str,
        state: str,
        paused: bool,
    ) -> None:
        """Render the AALC-style status header when the summary line changes."""
        mode = "PAUSED (F8 Resume)" if paused else "RUNNING (F8 Pause)"
        summary = (
            f"Run #{run_num} | Area {area} | Node {progress} | "
            f"Ore: {ore} | State: {state} | Mode: {mode}"
        )
        if summary == self._last_panel_text:
            return
        self._last_panel_text = summary
        self.console.print(
            Panel(escape(summary), title="Muv-Luv Maze Dive", expand=False)
        )
        if self._on_panel is not None:
            self._on_panel(summary)

    def save_stall_frame(self, rgb_image: Image.Image, tag: str) -> Path:
        """Save an unrecognized or stalled RGB frame into `logs/stalls/`."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_tag = _SAFE_TAG_RE.sub("_", tag).strip("_") or "stall"
        out_path = self.stalls_dir / f"{timestamp}_{safe_tag}.png"
        rgb_image.save(out_path, format="PNG")
        self._debug_logger.warning("Saved stall frame to %s", out_path)
        return out_path

    def close(self) -> None:
        """Flush and close file handlers cleanly."""
        for logger_obj, handler in (
            (self._status_logger, self._status_handler),
            (self._debug_logger, self._debug_handler),
        ):
            logger_obj.removeHandler(handler)
            handler.flush()
            handler.close()
