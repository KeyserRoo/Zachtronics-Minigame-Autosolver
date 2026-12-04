from __future__ import annotations

import curses
import threading
from collections.abc import Sequence

from controller import RunSummary, SolverController
from solvers.base import BaseSolver


def _safe_addstr(win: curses.window, y: int, x: int, text: str, attr: int = 0) -> None:
    max_y, max_x = win.getmaxyx()
    if y < 0 or y >= max_y or x < 0 or x >= max_x:
        return
    clipped = text[: max(0, max_x - x - 1)]
    if not clipped:
        return
    try:
        win.addstr(y, x, clipped, attr)
    except curses.error:
        pass


def _init_colors() -> None:
    if not curses.has_colors():
        return
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_CYAN, -1)
    curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_CYAN)
    curses.init_pair(3, curses.COLOR_GREEN, -1)
    curses.init_pair(4, curses.COLOR_YELLOW, -1)


def _group_solvers_by_game(
    solvers: Sequence[BaseSolver],
) -> list[tuple[str, list[BaseSolver]]]:
    """Group solvers by parent `game_title` while preserving registration order."""
    grouped: dict[str, list[BaseSolver]] = {}
    for solver in solvers:
        grouped.setdefault(solver.game_title, []).append(solver)
    return list(grouped.items())


def _select_game_group_screen(
    stdscr: curses.window,
    groups: Sequence[tuple[str, list[BaseSolver]]],
    selected_idx: int,
    last_summary: RunSummary | None,
) -> tuple[int, tuple[str, list[BaseSolver]] | None]:
    """Render the main game selector (one entry per parent game; submenu indicator when >1)."""
    total_items = len(groups) + 1  # +1 for Quit
    stdscr.nodelay(False)
    stdscr.timeout(100)

    while True:
        stdscr.erase()
        _safe_addstr(
            stdscr,
            1,
            2,
            "ZACHTRONICS MINIGAME AUTOSOLVER",
            curses.color_pair(1) | curses.A_BOLD,
        )
        _safe_addstr(
            stdscr,
            2,
            2,
            "Use [↑/↓] to select a game, [ENTER] to continue, or [Q/ESC] to quit.",
        )

        row = 4
        if last_summary is not None:
            color = curses.color_pair(4) if last_summary.interrupted else curses.color_pair(3)
            _safe_addstr(
                stdscr,
                row,
                2,
                f"Last Session: {last_summary.status_label}",
                color | curses.A_BOLD,
            )
            row += 2

        _safe_addstr(stdscr, row, 2, "Select Game:", curses.A_BOLD)
        row += 2

        for idx, (game_title, game_solvers) in enumerate(groups):
            is_sel = idx == selected_idx
            prefix = " ▶ " if is_sel else "   "
            if len(game_solvers) == 1:
                text = game_solvers[0].display_name
            else:
                text = f"{game_title} ({len(game_solvers)} options) ▸"
            label = f"{prefix}{idx + 1}. {text} "
            attr = curses.color_pair(2) | curses.A_BOLD if is_sel else curses.A_NORMAL
            _safe_addstr(stdscr, row + idx, 2, label, attr)

        quit_idx = len(groups)
        is_quit_sel = selected_idx == quit_idx
        quit_prefix = " ▶ " if is_quit_sel else "   "
        quit_attr = curses.color_pair(2) | curses.A_BOLD if is_quit_sel else curses.A_DIM
        _safe_addstr(stdscr, row + quit_idx + 1, 2, f"{quit_prefix}Quit ", quit_attr)

        stdscr.refresh()

        ch = stdscr.getch()
        if ch == -1:
            continue
        if ch in (curses.KEY_UP, ord("k"), ord("K")):
            selected_idx = (selected_idx - 1) % total_items
        elif ch in (curses.KEY_DOWN, ord("j"), ord("J")):
            selected_idx = (selected_idx + 1) % total_items
        elif ch in (ord("q"), ord("Q"), 27):
            return selected_idx, None
        elif ord("1") <= ch <= ord("9"):
            num_idx = ch - ord("1")
            if num_idx < len(groups):
                return num_idx, groups[num_idx]
        elif ch in (curses.KEY_ENTER, 10, 13):
            if selected_idx == quit_idx:
                return selected_idx, None
            return selected_idx, groups[selected_idx]


def _select_subsolver_screen(
    stdscr: curses.window,
    game_title: str,
    game_solvers: Sequence[BaseSolver],
) -> BaseSolver | None:
    """Render a submenu for games with multiple minigames or modes (`None` to go back)."""
    selected_idx = 0
    total_items = len(game_solvers) + 1  # +1 for Back
    stdscr.nodelay(False)
    stdscr.timeout(100)

    while True:
        stdscr.erase()
        _safe_addstr(
            stdscr,
            1,
            2,
            f"SELECT MODE / MINIGAME: {game_title}",
            curses.color_pair(1) | curses.A_BOLD,
        )
        _safe_addstr(
            stdscr,
            2,
            2,
            "Use [↑/↓] to select an option, [ENTER] to configure runs, or [ESC] to go back.",
        )

        row = 4
        for idx, solver in enumerate(game_solvers):
            is_sel = idx == selected_idx
            prefix = " ▶ " if is_sel else "   "
            label = f"{prefix}{idx + 1}. {solver.minigame_name} "
            attr = curses.color_pair(2) | curses.A_BOLD if is_sel else curses.A_NORMAL
            _safe_addstr(stdscr, row + idx, 2, label, attr)

        back_idx = len(game_solvers)
        is_back_sel = selected_idx == back_idx
        back_prefix = " ▶ " if is_back_sel else "   "
        back_attr = curses.color_pair(2) | curses.A_BOLD if is_back_sel else curses.A_DIM
        _safe_addstr(stdscr, row + back_idx + 1, 2, f"{back_prefix}Back ", back_attr)

        stdscr.refresh()

        ch = stdscr.getch()
        if ch == -1:
            continue
        if ch in (curses.KEY_UP, ord("k"), ord("K")):
            selected_idx = (selected_idx - 1) % total_items
        elif ch in (curses.KEY_DOWN, ord("j"), ord("J")):
            selected_idx = (selected_idx + 1) % total_items
        elif ch in (ord("q"), ord("Q"), 27):
            return None
        elif ord("1") <= ch <= ord("9"):
            num_idx = ch - ord("1")
            if num_idx < len(game_solvers):
                return game_solvers[num_idx]
        elif ch in (curses.KEY_ENTER, 10, 13):
            if selected_idx == back_idx:
                return None
            return game_solvers[selected_idx]


def _prompt_target_runs(
    stdscr: curses.window,
    solver: BaseSolver,
) -> tuple[bool, int | None]:
    """Prompt how many times the solver should finish (`None` = Unlimited)."""
    buffer = ""
    error_msg = ""
    stdscr.nodelay(False)
    stdscr.timeout(100)

    while True:
        stdscr.erase()
        _safe_addstr(
            stdscr,
            1,
            2,
            f"CONFIGURE SOLVER: {solver.display_name}",
            curses.color_pair(1) | curses.A_BOLD,
        )
        _safe_addstr(
            stdscr,
            3,
            2,
            "How many times should this solver successfully finish?",
            curses.A_BOLD,
        )
        _safe_addstr(stdscr, 4, 2, "• Type a positive number (e.g. 100) and press [ENTER]")
        _safe_addstr(stdscr, 5, 2, "• Or leave blank and press [ENTER] for Unlimited (∞)")
        _safe_addstr(stdscr, 6, 2, "• Press [ESC] to return to the game selector")

        _safe_addstr(
            stdscr,
            8,
            2,
            f"Target Finishes > {buffer}█",
            curses.color_pair(3) | curses.A_BOLD,
        )
        if not buffer:
            _safe_addstr(stdscr, 8, 22, "(default: Unlimited ∞)", curses.A_DIM)
        else:
            _safe_addstr(stdscr, 9, 2, f"Will stop after {buffer} successful solve(s).")

        if error_msg:
            _safe_addstr(stdscr, 11, 2, error_msg, curses.color_pair(4) | curses.A_BOLD)

        stdscr.refresh()

        ch = stdscr.getch()
        if ch == -1:
            continue
        if ch == 27:
            return False, None
        if ch in (curses.KEY_ENTER, 10, 13):
            if buffer == "":
                return True, None
            val = int(buffer)
            if val <= 0:
                error_msg = "Please enter a number greater than 0, or leave empty for Unlimited."
                continue
            return True, val
        if ch in (curses.KEY_BACKSPACE, 127, 8):
            buffer = buffer[:-1]
            error_msg = ""
        elif ord("0") <= ch <= ord("9") and len(buffer) < 9:
            buffer += chr(ch)
            error_msg = ""


def _run_solver_screen(
    stdscr: curses.window,
    controller: SolverController,
    solver: BaseSolver,
    target_runs: int | None,
) -> RunSummary:
    """Display live solver status while running in a background thread."""
    stop_event = threading.Event()
    state_completed = 0
    state_status = "Checking active window..."
    summary_holder: list[RunSummary] = []

    def on_status(completed: int, status_text: str) -> None:
        nonlocal state_completed, state_status
        state_completed = completed
        state_status = status_text

    def worker() -> None:
        summary_holder.append(
            controller.run_session(
                solver=solver,
                target_runs=target_runs,
                stop_event=stop_event,
                on_status=on_status,
            )
        )

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    stdscr.nodelay(True)
    stdscr.timeout(50)
    target_str = "Unlimited (∞)" if target_runs is None else str(target_runs)

    try:
        while thread.is_alive():
            stdscr.erase()
            _safe_addstr(
                stdscr,
                1,
                2,
                f"RUNNING SOLVER: {solver.display_name}",
                curses.color_pair(1) | curses.A_BOLD,
            )
            _safe_addstr(stdscr, 3, 2, f"Target Finishes : {target_str}")
            _safe_addstr(
                stdscr,
                4,
                2,
                f"Completed Runs  : {state_completed}"
                + (f" / {target_runs}" if target_runs is not None else ""),
                curses.color_pair(3) | curses.A_BOLD,
            )
            _safe_addstr(
                stdscr,
                6,
                2,
                f"Status          : {state_status}",
                curses.color_pair(4) | curses.A_BOLD,
            )
            _safe_addstr(
                stdscr,
                8,
                2,
                "Press [ESC], [Q], or [Ctrl+C] in terminal to stop and return to selector.",
            )
            stdscr.refresh()

            if stdscr.getch() in (27, ord("q"), ord("Q")):
                stop_event.set()
                break
    except KeyboardInterrupt:
        stop_event.set()

    thread.join()
    return summary_holder[0]


def run_interactive_selector(
    controller: SolverController,
    solvers: Sequence[BaseSolver],
) -> None:
    """Launch the alternate-buffer terminal REPL for selecting and running minigame solvers."""

    def _curses_main(stdscr: curses.window) -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        _init_colors()

        groups = _group_solvers_by_game(solvers)
        selected_idx = 0
        last_summary: RunSummary | None = None

        while True:
            try:
                selected_idx, chosen_group = _select_game_group_screen(
                    stdscr, groups, selected_idx, last_summary
                )
            except KeyboardInterrupt:
                break

            if chosen_group is None:
                break

            game_title, game_solvers = chosen_group
            if len(game_solvers) == 1:
                chosen_solver: BaseSolver | None = game_solvers[0]
            else:
                try:
                    chosen_solver = _select_subsolver_screen(stdscr, game_title, game_solvers)
                except KeyboardInterrupt:
                    continue

            if chosen_solver is None:
                continue

            try:
                confirmed, target_runs = _prompt_target_runs(stdscr, chosen_solver)
            except KeyboardInterrupt:
                continue

            if not confirmed:
                continue

            last_summary = _run_solver_screen(stdscr, controller, chosen_solver, target_runs)

    curses.wrapper(_curses_main)
