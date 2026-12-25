from pathlib import Path
import tomllib

from PIL import Image
import pytest

from muvluv_assist.config import (
    VALID_EXERCISE_DIFFICULTIES,
    VALID_MAIN_QUEST_MODES,
    AppConfig,
    DailyRoutineConfig,
    ExercisesConfig,
    ExtracurricularConfig,
    MainQuestConfig,
    SupportConfig,
    TuneUpRule,
    load_config,
    save_config,
    validate_config,
)
from muvluv_assist.logging_setup import AssistLogger


def test_load_default_config():
    cfg = load_config(Path("config.yaml"))
    assert isinstance(cfg, AppConfig)
    assert cfg.window.process_name == "muv_luv_girlsgardenx_cl.exe"
    assert cfg.window.window_title == "MUV-LUV GIRLS GARDEN X"
    assert cfg.window.canonical_size == (1920, 1013)
    assert cfg.window.screenshot_interval_sec == pytest.approx(0.7)
    assert cfg.window.click_cooldown_sec == pytest.approx(0.6)
    assert cfg.window.mouse_down_ms == 18
    assert cfg.window.pre_click_settle_ms == 15
    assert cfg.window.post_click_settle_ms == 15
    assert cfg.window.dry_run is False
    assert cfg.start_area.mode in ("current", "fixed", "progression")
    assert cfg.combat.auto_skip is True
    assert cfg.runner.pause_hotkey == "F8"
    assert cfg.runner.stop_hotkey == "F9"
    assert cfg.runner.stall_timeout_sec == pytest.approx(60.0)
    assert len(cfg.relic_priority) >= 1
    assert cfg.support.type_priority == ["Physical", "EN", "Agile"]
    assert SupportConfig().type_priority == ["Physical", "EN", "Agile"]
    assert cfg.tune_up.spend_mode in ("single", "multiple", "maximal")
    assert len(cfg.tune_up.priority_queue) >= 1
    assert isinstance(cfg.tune_up.priority_queue[0], TuneUpRule)


def test_load_config_deep_merges_partial_yaml_and_validates(tmp_path):
    partial = tmp_path / "partial.yaml"
    partial.write_text(
        "window:\n  dry_run: true\nstart_area:\n  mode: fixed\n  target_area: 23\n",
        encoding="utf-8",
    )
    cfg = load_config(partial)
    assert cfg.window.dry_run is True
    assert cfg.window.process_name == "muv_luv_girlsgardenx_cl.exe"
    assert cfg.start_area.mode == "fixed"
    assert cfg.start_area.target_area == 23
    assert len(cfg.tune_up.priority_queue) >= 1


def test_load_config_rejects_invalid_spend_mode(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("tune_up:\n  spend_mode: bogus\n", encoding="utf-8")
    with pytest.raises(ValueError, match="spend_mode"):
        load_config(bad)


def test_load_config_rejects_invalid_start_area_mode_and_cooldown(tmp_path):
    bad_mode = tmp_path / "bad_mode.yaml"
    bad_mode.write_text("start_area:\n  mode: random\n", encoding="utf-8")
    with pytest.raises(ValueError, match="start_area.mode"):
        load_config(bad_mode)

    bad_cooldown = tmp_path / "bad_cooldown.yaml"
    bad_cooldown.write_text("window:\n  click_cooldown_sec: 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="click_cooldown_sec"):
        load_config(bad_cooldown)


def test_status_logger_separates_info_and_debug_and_saves_stall(tmp_path):
    logger = AssistLogger(log_dir=tmp_path)
    logger.update_panel(
        run_num=1,
        area="023",
        progress="2/5",
        ore="190",
        state="SELECT_ROUTE",
        paused=False,
    )
    logger.status("[Run #1 | Area 023] Route -> Choosing BATTLE")
    logger.debug("OCR raw roi=(0,0,10,10) text=foo")
    stall = logger.save_stall_frame(Image.new("RGB", (32, 32), (10, 20, 30)), "unknown")
    logger.close()

    status_txt = (tmp_path / "status.log").read_text(encoding="utf-8")
    debug_txt = (tmp_path / "debug.log").read_text(encoding="utf-8")
    assert "Choosing BATTLE" in status_txt
    assert "OCR raw roi" not in status_txt
    assert "OCR raw roi" in debug_txt
    assert stall.exists() and stall.parent.name == "stalls"
    assert stall.name.endswith("_unknown.png")


def test_logger_handles_rich_markup_like_strings(tmp_path):
    logger = AssistLogger(log_dir=tmp_path, verbose=True)
    try:
        logger.status("OCR text=[/] and [/bold cyan]")
        logger.debug("OCR raw roi=(0,0,10,10) text=[/dim] [/]")
        logger.update_panel(
            run_num=2,
            area="023[/]",
            progress="1/5",
            ore="190[/dim]",
            state="UNKNOWN",
            paused=True,
        )
    finally:
        logger.close()

    status_txt = (tmp_path / "status.log").read_text(encoding="utf-8")
    debug_txt = (tmp_path / "debug.log").read_text(encoding="utf-8")
    assert "OCR text=[/] and [/bold cyan]" in status_txt
    assert "text=[/dim] [/]" in debug_txt


def test_status_logger_uses_rotating_handler_and_warning_error_methods(tmp_path):
    from logging.handlers import RotatingFileHandler

    seen_callbacks: list[str] = []
    logger = AssistLogger(log_dir=tmp_path, on_status=seen_callbacks.append)
    try:
        assert isinstance(logger._status_handler, RotatingFileHandler)
        assert logger._status_handler.maxBytes == 5 * 1024 * 1024
        assert logger._status_handler.backupCount == 3

        logger.warning("warn [msg]")
        logger.error("err [msg]")
    finally:
        logger.close()

    status_txt = (tmp_path / "status.log").read_text(encoding="utf-8")
    debug_txt = (tmp_path / "debug.log").read_text(encoding="utf-8")
    assert "[WARNING] warn [msg]" in status_txt
    assert "[ERROR] err [msg]" in status_txt
    assert "[WARNING] warn [msg]" in debug_txt
    assert "[ERROR] err [msg]" in debug_txt
    assert seen_callbacks == ["warn [msg]", "err [msg]"]


def test_pyproject_packaging_and_gitignore_entries():
    root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    req_deps = [
        line.strip()
        for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert pyproject["project"]["dependencies"] == req_deps
    assert pyproject["project"]["scripts"]["muvluv-assist"] == "muvluv_assist.cli:main"
    assert pyproject["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]

    gitignore_lines = {
        line.strip()
        for line in (root / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert {"*.egg-info/", "build/", "dist/"} <= gitignore_lines


def test_load_config_preserves_defaults_on_none_sections(tmp_path):
    cfg_path = tmp_path / "none_sections.yaml"
    cfg_path.write_text(
        "window:\nshop:\nrelic:\ntune_up:\nsupport:\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    defaults = AppConfig()
    assert cfg.window == defaults.window
    assert cfg.shop == defaults.shop
    assert cfg.relic_priority == defaults.relic_priority
    assert cfg.tune_up == defaults.tune_up
    assert cfg.support == defaults.support


@pytest.mark.parametrize(
    ("yaml_text", "expected_key"),
    [
        ("bogus_top: 1\n", "bogus_top"),
        ("shop:\n  bogus_shop: true\n", "bogus_shop"),
        ("relic:\n  bogus_relic: []\n", "bogus_relic"),
        (
            "tune_up:\n  priority_queue:\n    - tab: Daily\n      item: Skill\n      bogus_rule: 42\n",
            "bogus_rule",
        ),
    ],
)
def test_load_config_rejects_unknown_keys_with_value_error(
    tmp_path, yaml_text: str, expected_key: str
):
    bad = tmp_path / "unknown.yaml"
    bad.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError, match=expected_key):
        load_config(bad)


@pytest.mark.parametrize(
    "yaml_text",
    [
        "[]\n",
        "- item1\n- item2\n",
        "\"just a string\"\n",
        "shop: 123\n",
        "relic: \"bad\"\n",
        "tune_up:\n  priority_queue: \"not_a_list\"\n",
        "tune_up:\n  priority_queue:\n    - \"not_a_dict\"\n",
    ],
)
def test_load_config_rejects_non_mapping_root_and_sections(tmp_path, yaml_text: str):
    bad = tmp_path / "non_mapping.yaml"
    bad.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad)


def test_extracurricular_exercises_daily_config_defaults_and_validation(tmp_path):
    assert VALID_EXERCISE_DIFFICULTIES == (
        "highest",
        "normal",
        "hard",
        "expert",
        "legend",
        "endless",
    )

    cfg = AppConfig()
    assert isinstance(cfg.extracurricular, ExtracurricularConfig)
    assert cfg.extracurricular.enabled is True
    assert cfg.extracurricular.collect_all is True
    assert cfg.extracurricular.do_all is True
    assert cfg.extracurricular.allow_gem_refresh is False
    assert cfg.extracurricular.idle_mining_collect is True
    assert cfg.extracurricular.allow_gem_time_saving is False

    assert isinstance(cfg.exercises, ExercisesConfig)
    assert cfg.exercises.difficulty == "highest"
    assert cfg.exercises.auto_skip is True
    assert cfg.exercises.stop_on_zero_attempts is True
    assert cfg.exercises.max_defeat_retries == 1
    assert cfg.exercises.auto_formation == "none"
    assert cfg.exercises.equip_memory is True

    assert isinstance(cfg.daily, DailyRoutineConfig)
    assert cfg.daily.run_extracurricular is True
    assert cfg.daily.run_idle_mining is True
    assert cfg.daily.run_simulation is True
    assert cfg.daily.run_exercises is True
    assert cfg.daily.run_maze_dive is False

    # Round-trip save_config / load_config with custom values
    cfg.extracurricular.collect_all = False
    cfg.extracurricular.idle_mining_collect = False
    cfg.exercises.difficulty = "expert"
    cfg.exercises.max_defeat_retries = 2
    cfg.exercises.auto_formation = "attack"
    cfg.exercises.equip_memory = False
    cfg.daily.run_maze_dive = True
    cfg.daily.run_simulation = False

    saved_path = tmp_path / "roundtrip.yaml"
    save_config(cfg, saved_path)
    reloaded = load_config(saved_path)
    assert reloaded.extracurricular == cfg.extracurricular
    assert reloaded.exercises == cfg.exercises
    assert reloaded.daily == cfg.daily

    # Validation checks
    bad_diff = AppConfig(exercises=ExercisesConfig(difficulty="impossible"))
    with pytest.raises(ValueError, match="exercises.difficulty"):
        validate_config(bad_diff)

    bad_formation = AppConfig(exercises=ExercisesConfig(auto_formation="speed"))
    with pytest.raises(ValueError, match="exercises.auto_formation"):
        validate_config(bad_formation)

    bad_retries = AppConfig(exercises=ExercisesConfig(max_defeat_retries=-1))
    with pytest.raises(ValueError, match="exercises.max_defeat_retries"):
        validate_config(bad_retries)

    bad_yaml = tmp_path / "bad_exercises.yaml"
    bad_yaml.write_text("exercises:\n  difficulty: bogus\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exercises.difficulty"):
        load_config(bad_yaml)


def test_main_quest_config_defaults_roundtrip_and_validation(tmp_path):
    assert VALID_MAIN_QUEST_MODES == (
        "normal",
        "hard",
        "normal_then_hard",
        "hard_then_normal",
    )

    cfg = AppConfig()
    assert isinstance(cfg.main_quest, MainQuestConfig)
    assert cfg.main_quest.mode == "normal"
    assert cfg.main_quest.auto_skip_combat is True
    assert cfg.main_quest.auto_skip_scenario is True
    assert cfg.main_quest.max_defeat_retries == 1
    assert cfg.main_quest.auto_formation == "none"
    assert cfg.main_quest.equip_memory is True
    assert cfg.daily.run_main_quest is False

    cfg.main_quest.mode = "normal_then_hard"
    cfg.main_quest.auto_skip_combat = False
    cfg.main_quest.auto_skip_scenario = False
    cfg.main_quest.max_defeat_retries = 3
    cfg.main_quest.auto_formation = "balance"
    cfg.main_quest.equip_memory = False
    cfg.daily.run_main_quest = True

    saved_path = tmp_path / "mq_roundtrip.yaml"
    save_config(cfg, saved_path)
    reloaded = load_config(saved_path)
    assert reloaded.main_quest == cfg.main_quest
    assert reloaded.daily.run_main_quest is True

    with pytest.raises(ValueError, match="main_quest.mode"):
        validate_config(AppConfig(main_quest=MainQuestConfig(mode="nightmare")))

    with pytest.raises(ValueError, match="main_quest.auto_formation"):
        validate_config(AppConfig(main_quest=MainQuestConfig(auto_formation="speed")))

    with pytest.raises(ValueError, match="main_quest.max_defeat_retries"):
        validate_config(AppConfig(main_quest=MainQuestConfig(max_defeat_retries=-1)))


def test_route_auto_give_up_config_validation():
    from muvluv_assist.config import RouteConfig

    cfg = AppConfig()
    assert cfg.route.auto_give_up_after_battles == 0
    validate_config(AppConfig(route=RouteConfig(auto_give_up_after_battles=3)))
    with pytest.raises(ValueError, match="auto_give_up_after_battles"):
        validate_config(AppConfig(route=RouteConfig(auto_give_up_after_battles=-1)))

