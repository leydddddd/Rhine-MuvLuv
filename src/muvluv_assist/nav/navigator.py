"""Shortest-path UI navigator with active-run barrier guards and modal unwinding."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any

from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.states import ScreenState
from muvluv_assist.nav.graph import (
    NavEdge,
    NavigationGraph,
    ResolvedLocation,
)

_NON_CLOSING_EDGE_KINDS: frozenset[str] = frozenset({"forward", "tab", "back", "result_exit"})
_MODAL_CLOSE_ROLES: tuple[str, ...] = ("popup_close", "close_x", "volunteer_close", "idle_close")
_SAFE_UNWIND_ROLES: tuple[str, ...] = (
    "popup_close",
    "close_x",
    "back",
    "result_home",
    "home_header",
    "home_tab",
)
_ACTIVE_RUN_BARRIER_STATES: frozenset[ScreenState] = frozenset(
    {
        ScreenState.COMBAT,
        ScreenState.SELECT_RELIC,
        ScreenState.SELECT_ROUTE,
        ScreenState.EVENT,
        ScreenState.REST,
        ScreenState.SHOP,
        ScreenState.TUNE_UP,
        ScreenState.SEARCH_RESULTS,
    }
)


class NavStatus(str, Enum):
    """Outcome of a single `ScreenNavigator.step_toward` call."""

    ARRIVED = "ARRIVED"
    STEPPED = "STEPPED"
    WAIT = "WAIT"
    BLOCKED_IN_ACTIVE_RUN = "BLOCKED_IN_ACTIVE_RUN"
    UNREACHABLE = "UNREACHABLE"
    STUCK = "STUCK"


@dataclass(frozen=True)
class NavStepResult:
    """Structured outcome returned by `ScreenNavigator.step_toward`."""

    status: NavStatus
    action: str
    edge: NavEdge | None = None
    node_id: str | None = None


class ActionCycleDetector:
    """Detects consecutive 1-step repeats and 2-step alternating ping-pong cycles."""

    def __init__(self, *, repeat_limit: int = 25, cycle_pairs: int = 12) -> None:
        if repeat_limit < 1:
            raise ValueError(f"repeat_limit must be >= 1, got {repeat_limit}")
        if cycle_pairs < 1:
            raise ValueError(f"cycle_pairs must be >= 1, got {cycle_pairs}")
        self.repeat_limit = repeat_limit
        self.cycle_pairs = cycle_pairs
        self._last_key: tuple[Any, str] | None = None
        self._same_count: int = 0
        self._history: deque[tuple[Any, str]] = deque(maxlen=cycle_pairs * 2)

    @staticmethod
    def _fmt_state(state: Any) -> str:
        return state.value if isinstance(state, Enum) else str(state)

    def reset_streak(self) -> None:
        """Reset only the consecutive identical-action streak (e.g. on WAIT)."""
        self._last_key = None
        self._same_count = 0

    def reset(self) -> None:
        """Clear both streak and 2-step cycle history (e.g. on COMBAT/TUNE_UP)."""
        self.reset_streak()
        self._history.clear()

    def record(self, key: tuple[Any, str]) -> str | None:
        """Record a non-WAIT `(state, action)` key; return a description if stuck."""
        if key == self._last_key:
            self._same_count += 1
        else:
            self._last_key = key
            self._same_count = 1
        self._history.append(key)

        if self._same_count >= self.repeat_limit:
            return f"repeating {self._fmt_state(key[0])} ({key[1]}) {self.repeat_limit}x"

        window = self.cycle_pairs * 2
        if len(self._history) == window:
            a, b = self._history[0], self._history[1]
            if (
                a != b
                and all(self._history[i] == a for i in range(0, window, 2))
                and all(self._history[i] == b for i in range(1, window, 2))
            ):
                return (
                    f"in 2-step cycle {self._fmt_state(a[0])} ({a[1]}) "
                    f"<-> {self._fmt_state(b[0])} ({b[1]}) {self.cycle_pairs}x"
                )
        return None


class ScreenNavigator:
    """Executes one safe graph-guided navigation step toward target canonical nodes."""

    def __init__(
        self,
        graph: NavigationGraph,
        input_ctrl: Any,
        logger: AssistLogger,
        *,
        max_same_edge_retries: int = 6,
    ) -> None:
        if max_same_edge_retries < 0:
            raise ValueError(f"max_same_edge_retries must be >= 0, got {max_same_edge_retries}")
        self.graph = graph
        self.input_ctrl = input_ctrl
        self.logger = logger
        self.max_same_edge_retries = max_same_edge_retries
        self._last_attempt_key: tuple[str | None, str | None, str] | None = None
        self._same_attempt_count: int = 0

    def reset(self) -> None:
        """Clear consecutive edge retry tracking."""
        self._last_attempt_key = None
        self._same_attempt_count = 0

    def _can_attempt(self, attempt_key: tuple[str | None, str | None, str]) -> bool:
        """Return True if `attempt_key` has not yet reached `max_same_edge_retries`."""
        if attempt_key == self._last_attempt_key:
            return self._same_attempt_count < self.max_same_edge_retries
        return self.max_same_edge_retries > 0

    def _record_attempt(self, attempt_key: tuple[str | None, str | None, str]) -> bool:
        """Increment streak for `attempt_key`; return False once retries exceed limit."""
        if attempt_key == self._last_attempt_key:
            self._same_attempt_count += 1
        else:
            self._last_attempt_key = attempt_key
            self._same_attempt_count = 1
        return self._same_attempt_count <= self.max_same_edge_retries

    def _click(
        self,
        btn_path: str,
        target_pt: tuple[int, int] | None,
        hwnd: int,
        client_size: tuple[int, int],
    ) -> bool:
        if btn_path and hasattr(self.input_ctrl, "click_button"):
            return bool(self.input_ctrl.click_button(btn_path, target_pt, client_size))
        if target_pt is not None:
            return bool(self.input_ctrl.click_client(hwnd, target_pt, client_size))
        return False

    def _edge_exists_in_live_ui(
        self,
        edge: NavEdge,
        location: ResolvedLocation,
    ) -> bool:
        ui_match = location.ui_match
        if ui_match is None or (not ui_match.buttons and not ui_match.button_paths):
            return True
        if edge.button_path:
            edge_path_low = edge.button_path.strip().lower()
            for raw_path in ui_match.button_paths.values():
                path_low = raw_path.strip().lower()
                if (
                    path_low == edge_path_low
                    or path_low.endswith("/" + edge_path_low)
                    or edge_path_low.endswith("/" + path_low)
                ):
                    return True
        if edge.role and edge.role in ui_match.buttons:
            return True
        return False

    def _resolve_edge_target(
        self,
        edge: NavEdge,
        location: ResolvedLocation,
    ) -> tuple[str, tuple[int, int] | None]:
        ui_match = location.ui_match
        if ui_match is not None:
            if edge.button_path:
                edge_path_low = edge.button_path.strip().lower()
                for role_key, raw_path in ui_match.button_paths.items():
                    if raw_path.strip().lower() == edge_path_low:
                        pt = ui_match.buttons.get(role_key) or edge.fallback_xy
                        return raw_path, pt
                for role_key, raw_path in ui_match.button_paths.items():
                    path_low = raw_path.strip().lower()
                    if (
                        path_low.endswith("/" + edge_path_low)
                        or edge_path_low.endswith("/" + path_low)
                    ):
                        pt = ui_match.buttons.get(role_key) or edge.fallback_xy
                        return raw_path, pt
            if edge.role and edge.role in ui_match.buttons:
                return (
                    ui_match.button_paths.get(edge.role, edge.button_path),
                    ui_match.buttons[edge.role],
                )
        return edge.button_path, edge.fallback_xy

    def _find_modal_close(
        self,
        location: ResolvedLocation,
    ) -> tuple[str, str, tuple[int, int]] | None:
        ui_match = location.ui_match
        if ui_match is None:
            return None
        for role in _MODAL_CLOSE_ROLES:
            if role in ui_match.buttons:
                return role, ui_match.button_paths.get(role, ""), ui_match.buttons[role]
        return None

    def _is_unexpected_blocking_modal(
        self,
        location: ResolvedLocation,
        targets: set[str],
    ) -> bool:
        if location.screen_state == ScreenState.PROMO_POPUP:
            return True
        if not location.window_stack:
            return False
        top_window = location.window_stack[-1]
        if top_window in targets:
            return False
        non_closing_path = self.graph.shortest_path(
            top_window,
            targets,
            allowed_kinds=set(_NON_CLOSING_EDGE_KINDS),
        )
        if non_closing_path is None:
            return True
        full_path = self.graph.shortest_path(top_window, targets)
        return full_path is not None and full_path[0].kind == "close_modal"

    def step_toward(
        self,
        target_nodes: str | set[str] | frozenset[str],
        location: ResolvedLocation,
        hwnd: int,
        client_size: tuple[int, int],
    ) -> NavStepResult:
        """Advance one step toward `target_nodes`, enforcing safety barriers and loop bounds."""
        targets = {target_nodes} if isinstance(target_nodes, str) else set(target_nodes)

        # 1. Arrival check.
        if location.node_id is not None and location.node_id in targets:
            self.reset()
            return NavStepResult(
                status=NavStatus.ARRIVED,
                action=f"arrived:{location.node_id}",
                edge=None,
                node_id=location.node_id,
            )

        # 2. Transition wait.
        if location.in_transition or location.screen_state == ScreenState.TRANSITION:
            return NavStepResult(
                status=NavStatus.WAIT,
                action="wait_transition",
                edge=None,
                node_id=location.node_id,
            )

        # 3. Active-run safety barrier: never click or unwind out of mid-run gameplay.
        if self.graph.is_active_run_barrier(location.node_id) or (
            location.node_id is None and location.screen_state in _ACTIVE_RUN_BARRIER_STATES
        ):
            self.logger.debug(
                f"Nav blocked in active run node={location.node_id!r} state={location.screen_state.value}"
            )
            return NavStepResult(
                status=NavStatus.BLOCKED_IN_ACTIVE_RUN,
                action=f"blocked:{location.node_id or location.screen_state.value}",
                edge=None,
                node_id=location.node_id,
            )

        # 4. Unwind unexpected blocking modals when a modal close button is present.
        if self._is_unexpected_blocking_modal(location, targets):
            modal_close = self._find_modal_close(location)
            if modal_close is not None:
                close_role, btn_path, target_pt = modal_close
                top_win = location.window_stack[-1] if location.window_stack else "__modal__"
                attempt_key = (location.node_id, top_win, close_role)
                if not self._can_attempt(attempt_key):
                    self.logger.status(
                        f"Nav stuck closing modal node={location.node_id!r} role={close_role!r}"
                    )
                    return NavStepResult(
                        status=NavStatus.STUCK,
                        action=f"stuck_modal:{close_role}",
                        edge=None,
                        node_id=location.node_id,
                    )
                if not self._click(btn_path, target_pt, hwnd, client_size):
                    return NavStepResult(
                        status=NavStatus.WAIT,
                        action=f"click_wait_modal:{close_role}",
                        edge=None,
                        node_id=location.node_id,
                    )
                self._record_attempt(attempt_key)
                self.logger.debug(
                    f"Nav unwinding modal node={location.node_id!r} role={close_role!r} pt={target_pt}"
                )
                return NavStepResult(
                    status=NavStatus.STEPPED,
                    action=f"unwind_modal:{close_role}",
                    edge=None,
                    node_id=location.node_id,
                )

        # 5. Shortest-path routing when current node is mapped.
        path: list[NavEdge] | None = None
        if location.node_id is not None:
            ui_match = location.ui_match
            if ui_match is not None and (ui_match.buttons or ui_match.button_paths):
                excluded_first_edges = {
                    (edge.src, edge.dst, edge.role)
                    for edge in self.graph._outgoing.get(location.node_id, ())
                    if not self._edge_exists_in_live_ui(edge, location)
                }
                path = self.graph.shortest_path(
                    location.node_id,
                    targets,
                    excluded_first_edges=excluded_first_edges,
                )
                if not path:
                    has_safe_unwind = any(
                        role in ui_match.buttons for role in _SAFE_UNWIND_ROLES
                    )
                    if not has_safe_unwind:
                        path = self.graph.shortest_path(location.node_id, targets)
            else:
                path = self.graph.shortest_path(location.node_id, targets)
        if path:
            edge = path[0]
            btn_path, target_pt = self._resolve_edge_target(edge, location)
            if not btn_path and target_pt is None:
                return NavStepResult(
                    status=NavStatus.UNREACHABLE,
                    action=f"no_target_button:{edge.src}->{edge.dst}",
                    edge=edge,
                    node_id=location.node_id,
                )
            attempt_key = (location.node_id, edge.dst, edge.role)
            if not self._can_attempt(attempt_key):
                self.logger.status(
                    f"Nav stuck at {location.node_id!r} trying {edge.role!r} -> {edge.dst!r}"
                )
                return NavStepResult(
                    status=NavStatus.STUCK,
                    action=f"stuck:{edge.src}->{edge.dst}:{edge.role}",
                    edge=edge,
                    node_id=location.node_id,
                )
            if not self._click(btn_path, target_pt, hwnd, client_size):
                return NavStepResult(
                    status=NavStatus.WAIT,
                    action=f"click_wait:{edge.src}->{edge.dst}:{edge.role}",
                    edge=edge,
                    node_id=location.node_id,
                )
            self._record_attempt(attempt_key)
            self.logger.debug(
                f"Nav step {edge.src} -> {edge.dst} via {edge.role!r} pt={target_pt}"
            )
            return NavStepResult(
                status=NavStatus.STEPPED,
                action=f"edge:{edge.src}->{edge.dst}:{edge.role}",
                edge=edge,
                node_id=location.node_id,
            )

        # Fallback unwind on unmapped non-barrier nodes if safe unwind buttons exist.
        if location.ui_match is not None:
            for role in _SAFE_UNWIND_ROLES:
                if role in location.ui_match.buttons:
                    btn_path = location.ui_match.button_paths.get(role, "")
                    target_pt = location.ui_match.buttons[role]
                    attempt_key = (location.node_id, "__unwind__", role)
                    if not self._can_attempt(attempt_key):
                        self.logger.status(
                            f"Nav stuck unwinding unmapped node={location.node_id!r} role={role!r}"
                        )
                        return NavStepResult(
                            status=NavStatus.STUCK,
                            action=f"stuck_unwind:{role}",
                            edge=None,
                            node_id=location.node_id,
                        )
                    if not self._click(btn_path, target_pt, hwnd, client_size):
                        return NavStepResult(
                            status=NavStatus.WAIT,
                            action=f"click_wait_unwind:{role}",
                            edge=None,
                            node_id=location.node_id,
                        )
                    self._record_attempt(attempt_key)
                    self.logger.debug(
                        f"Nav fallback unwind node={location.node_id!r} role={role!r} pt={target_pt}"
                    )
                    return NavStepResult(
                        status=NavStatus.STEPPED,
                        action=f"unwind:{role}",
                        edge=None,
                        node_id=location.node_id,
                    )

        return NavStepResult(
            status=NavStatus.UNREACHABLE,
            action=f"unreachable:{location.node_id}",
            edge=None,
            node_id=location.node_id,
        )
