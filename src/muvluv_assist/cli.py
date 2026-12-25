"""Command-line entrypoint for Muv-Luv Girls Garden X Maze Dive Assistant."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml

from muvluv_assist.config import AppConfig, load_config
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.runner import MazeRunner
from muvluv_assist.maze.states import classify_screen
from muvluv_assist.maze.tuneup import TuneUpSpender, _detect_active_tab
from muvluv_assist.native_bridge import ensure_native_bridge_attached
from muvluv_assist.paths import default_config_path, default_log_dir
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.vision.roi import pil_to_bgr
from muvluv_assist.win32.input import (
    DirectBridgeInputController,
    DryRunInputController,
    FgFlashInputController,
)
from muvluv_assist.win32.window import GameWindowController


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="muvluv-assist",
        description="Background-capable Maze Dive Assistant for Muv-Luv Girls Garden X.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML configuration file (defaults to ./config.yaml if present).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a single bounded diagnostic pass logging planned clicks without Win32 input.",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Maximum Maze Dive runs to complete before stopping (0 = unlimited).",
    )
    parser.add_argument(
        "--calibrate-tuneup",
        action="store_true",
        help="Wake game window, inspect Tune-up Ore/Multiplier/Today's Limit/cards, and exit.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print DEBUG diagnostic lines to the console in addition to logs/debug.log.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory for status.log, debug.log, and stalls/ PNGs (default: logs).",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the PySide6 desktop UI instead of running headless in the terminal.",
    )
    return parser


def _load_app_config(config_path: Path | None) -> AppConfig:
    if config_path is not None:
        if not config_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        return load_config(config_path)

    default_path = default_config_path()
    if default_path.is_file():
        return load_config(default_path)
    return AppConfig()


def _run_calibrate_tuneup(
    cfg: AppConfig,
    window_ctrl: GameWindowController,
    ocr: OcrEngine,
    logger: AssistLogger,
) -> int:
    rgb_img = window_ctrl.wake_and_send_back()
    bgr = pil_to_bgr(rgb_img)
    obs = classify_screen(bgr, ocr)

    dry_input = DryRunInputController(
        logger,
        cooldown_sec=cfg.window.click_cooldown_sec,
        canonical_size=cfg.window.canonical_size,
    )
    spender = TuneUpSpender(cfg.tune_up, ocr, dry_input, logger)

    active_tab = _detect_active_tab(bgr)
    ore = spender.read_ore(bgr)
    multiplier = spender.read_multiplier(bgr)
    daily_limit = spender.read_daily_limit(bgr)
    cards = spender.inspect_cards(bgr)

    limit_str = f"{daily_limit[0]}/{daily_limit[1]}" if daily_limit is not None else "N/A"
    lines = [
        "=== Tune-up ROI Calibration ===",
        f"Screen State: {obs.state.value} (header={obs.header_text!r})",
        f"Frame Size: {rgb_img.width}x{rgb_img.height}",
        f"Active Tab: {active_tab or 'Unknown'}",
        f"Ore Balance: {ore if ore is not None else 'Unknown'}",
        (
            f"Multiplier: {multiplier or '?'} "
            f"(configured mode={cfg.tune_up.spend_mode!r}, "
            f"multiple={cfg.tune_up.multiple_label!r}, "
            f"maximal={cfg.tune_up.maximal_label!r})"
        ),
        f"Today's Limit: {limit_str}",
        f"Cards Detected ({len(cards)}):",
    ]
    for idx, card in enumerate(cards, start=1):
        lines.append(
            f"  [{idx}] {card.title} | {card.level_text or '?'} | "
            f"state={card.button_state} | cost={card.cost} | btn={card.button_xy}"
        )

    for line in lines:
        print(line)
    logger.status(
        f"[Calibrate Tune-up] state={obs.state.value} tab={active_tab or '?'} "
        f"ore={ore} mult={multiplier or '?'} limit={limit_str} cards={len(cards)}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint supporting `--config`, `--dry-run`, `--max-runs`, `--calibrate-tuneup`, and `--verbose`."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    log_dir = args.log_dir if args.log_dir is not None else default_log_dir()

    if args.ui:
        from muvluv_assist.ui.app import launch_ui

        return launch_ui(config_path=args.config, log_dir=log_dir, verbose=args.verbose)

    if args.max_runs is not None and args.max_runs < 0:
        print("Error: --max-runs must be >= 0", file=sys.stderr)
        return 1

    try:
        cfg = _load_app_config(args.config)
    except (FileNotFoundError, ValueError, OSError, yaml.YAMLError) as exc:
        print(f"Error loading config: {exc}", file=sys.stderr)
        return 1

    if args.max_runs is not None:
        cfg.runner.max_runs = args.max_runs

    effective_dry_run = bool(args.dry_run or cfg.window.dry_run)
    if effective_dry_run:
        cfg.window.dry_run = True

    logger = AssistLogger(log_dir, verbose=args.verbose)
    bridge_ctrl: DirectBridgeInputController | None = None
    try:
        window_ctrl = GameWindowController(cfg.window)
        ocr = OcrEngine()

        if args.calibrate_tuneup:
            try:
                return _run_calibrate_tuneup(cfg, window_ctrl, ocr, logger)
            except (RuntimeError, OSError) as exc:
                logger.status(f"[Calibrate Tune-up] Window error: {exc}")
                return 1

        try:
            window_ctrl.wake_and_send_back()
        except (RuntimeError, OSError) as exc:
            logger.status(f"Failed to wake game window: {exc}")
            return 1

        if effective_dry_run:
            input_ctrl = DryRunInputController(
                logger,
                cooldown_sec=cfg.window.click_cooldown_sec,
                canonical_size=cfg.window.canonical_size,
            )
            mode_label = "DRY-RUN"
        else:
            exec_mode = getattr(cfg.window, "execution_mode", "semi_background")
            if exec_mode == "direct_bridge":
                if getattr(cfg.window, "native_attach", True):
                    attach_res = ensure_native_bridge_attached(
                        bridge_url=cfg.window.bridge_url,
                        process_name=cfg.window.process_name,
                        delivery_mode=cfg.window.native_delivery_mode,
                        loader_dir=cfg.window.native_loader_dir,
                    )
                    if attach_res.ok:
                        logger.status(f"[NativeBridge] {attach_res.message}")
                    else:
                        logger.warning(f"[NativeBridge] Attach warning: {attach_res.message}")
                bridge_ctrl = DirectBridgeInputController(
                    cooldown_sec=cfg.window.click_cooldown_sec,
                    mouse_down_ms=cfg.window.mouse_down_ms,
                    canonical_size=cfg.window.canonical_size,
                    bridge_url=cfg.window.bridge_url,
                    timeout_sec=cfg.window.bridge_timeout_sec,
                )
                input_ctrl = bridge_ctrl
                try:
                    bridge_ctrl.apply_battle_config(
                        cfg.window.bypass_skip_lock,
                        cfg.window.battle_time_scale,
                    )
                except Exception as exc:
                    logger.debug(f"[NativeBridge] apply_battle_config failed: {exc}")
            else:
                input_ctrl = FgFlashInputController(
                    cooldown_sec=cfg.window.click_cooldown_sec,
                    mouse_down_ms=cfg.window.mouse_down_ms,
                    canonical_size=cfg.window.canonical_size,
                    pre_click_settle_ms=cfg.window.pre_click_settle_ms,
                    post_click_settle_ms=cfg.window.post_click_settle_ms,
                )
            mode_label = "LIVE"

        logger.status(
            f"Starting Maze Dive Assistant ({mode_label}) | "
            f"start_area={cfg.start_area.mode}:{cfg.start_area.target_area} | "
            f"max_runs={cfg.runner.max_runs} | "
            f"hotkeys={cfg.runner.pause_hotkey}/{cfg.runner.stop_hotkey}"
        )
        runner = MazeRunner(cfg, window_ctrl, input_ctrl, ocr, logger)
        runner.run_loop(max_steps=1 if effective_dry_run else None)
        return 0
    finally:
        if bridge_ctrl is not None:
            try:
                bridge_ctrl.apply_battle_config(cfg.window.bypass_skip_lock, 1.0)
            except Exception as exc:
                logger.debug(f"[NativeBridge] apply_battle_config failed: {exc}")
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
