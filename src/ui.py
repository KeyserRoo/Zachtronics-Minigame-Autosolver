from __future__ import annotations

import curses
import threading
from collections.abc import Sequence

from controller import RunProgress, RunSummary, SolverController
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
    curses.init_pair(1, curses.COLOR_CYAN, -1)     # Title / accents
    curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_CYAN)  # Highlighted menu item
    curses.init_pair(3, curses.COLOR_GREEN, -1)    # Success / progress
    curses.init_pair(4, curses.COLOR_YELLOW, -1)   # Warning / interrupted
    curses.init_pair(5, curses.COLOR_WHITE, -1)    # Muted / normal


def _select_solver_screen(
    stdscr: curses.window,
    solvers: Sequence[BaseSolver],
    selected_idx: int,
    last_summary: RunSummary | None,
) -> tuple[int, BaseSolver | None]:
    """Render the arrow-key level selector and return (new_idx, chosen_solver_or_None_to_quit)."""
    total_items = len(solvers) + 1  # +1 for Quit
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
            "Use [↑/↓] to select a game, [ENTER] to configure runs, or [Q/ESC] to quit.",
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

        _safe_addstr(stdscr, row, 2, "Select Minigame Solver:", curses.A_BOLD)
        row += 2

        for idx, solver in enumerate(solvers):
            is_sel = idx == selected_idx
            prefix = " ▶ " if is_sel else "   "
            label = f"{prefix}{idx + 1}. {solver.display_name}  [{solver.key}] "
            attr = curses.color_pair(2) | curses.A_BOLD if is_sel else curses.A_NORMAL
            _safe_addstr(stdscr, row + idx, 2, label, attr)

        quit_idx = len(solvers)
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
        elif ch in (ord("q"), ord("Q"), 27):  # q or ESC
            return selected_idx, None
        elif ord("1") <= ch <= ord("9"):
            num_idx = ch - ord("1")
            if num_idx < len(solvers):
                return num_idx, solvers[num_idx]
        elif ch in (curses.KEY_ENTER, 10, 13):
            if selected_idx == quit_idx:
                return selected_idx, None
            return selected_idx, solvers[selected_idx]


def _prompt_target_runs(
    stdscr: curses.window,
    solver: BaseSolver,
) -> tuple[bool, int | None]:
    """Prompt how many times the solver should finish.

    Returns (confirmed, target_runs) where target_runs=None means Unlimited.
    """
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
        _safe_addstr(
            stdscr,
            4,
            2,
            "• Type a positive number (e.g. 100) and press [ENTER]",
        )
        _safe_addstr(
            stdscr,
            5,
            2,
            "• Or leave blank and press [ENTER] for Unlimited (∞)",
        )
        _safe_addstr(
            stdscr,
            6,
            2,
            "• Press [ESC] to return to the game selector",
        )

        display_val = buffer if buffer else "Unlimited (∞)"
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
            _safe_addstr(stdscr, 9, 2, f"Will stop after {display_val} successful solve(s).")

        if error_msg:
            _safe_addstr(stdscr, 11, 2, error_msg, curses.color_pair(4) | curses.A_BOLD)

        stdscr.refresh()

        ch = stdscr.getch()
        if ch == -1:
            continue
        if ch == 27:  # ESC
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
    """Display live solver progress and allow interrupting via global ESC or terminal keys."""
    stop_event = threading.Event()
    latest_progress: list[RunProgress | None] = [None]
    summary_holder: list[RunSummary | None] = [None]
    lock = threading.Lock()

    def on_progress(prog: RunProgress) -> None:
        with lock:
            latest_progress[0] = prog

    def worker() -> None:
        summary = controller.run_session(
            solver=solver,
            target_runs=target_runs,
            stop_event=stop_event,
            on_progress=on_progress,
            enable_global_esc=True,
        )
        with lock:
            summary_holder[0] = summary

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    stdscr.nodelay(True)
    stdscr.timeout(50)

    try:
        while thread.is_alive():
            with lock:
                prog = latest_progress[0]

            stdscr.erase()
            _safe_addstr(
                stdscr,
                1,
                2,
                f"RUNNING SOLVER: {solver.display_name}",
                curses.color_pair(1) | curses.A_BOLD,
            )

            target_str = "Unlimited (∞)" if target_runs is None else str(target_runs)
            completed = prog.completed_runs if prog is not None else 0
            attempt = prog.current_attempt if prog is not None else 1
            ratio = prog.attempt_progress if prog is not None else 0.0
            global_ok = prog.global_hotkey_active if prog is not None else False
            paused = prog.is_paused_for_focus if prog is not None else True
            focus_status = (
                prog.focus_status
                if (prog is not None and prog.focus_status)
                else "Checking active window..."
            )

            _safe_addstr(stdscr, 3, 2, f"Target Finishes : {target_str}")
            _safe_addstr(
                stdscr,
                4,
                2,
                f"Completed Runs  : {completed}"
                + (f" / {target_runs}" if target_runs is not None else ""),
                curses.color_pair(3) | curses.A_BOLD,
            )

            focus_attr = (
                curses.color_pair(4) | curses.A_BOLD
                if paused
                else curses.color_pair(3) | curses.A_BOLD
            )
            _safe_addstr(stdscr, 6, 2, f"Window Safety   : {focus_status}", focus_attr)

            bar_width = 24
            filled = int(round(ratio * bar_width))
            bar = "█" * filled + "░" * (bar_width - filled)
            state_tag = "PAUSED" if paused else "2.0s stub"
            _safe_addstr(
                stdscr,
                8,
                2,
                f"Solving Game #{attempt}: [{bar}] {int(ratio * 100):3d}% ({state_tag})",
            )

            hotkey_status = (
                "ACTIVE (press ESC in any window to stop)"
                if global_ok
                else "TERMINAL ONLY (grant Accessibility permission for global ESC)"
            )
            _safe_addstr(stdscr, 10, 2, f"Global ESC Hook : {hotkey_status}")
            _safe_addstr(
                stdscr,
                12,
                2,
                "Press [ESC], [Q], or [Ctrl+C] at any time to interrupt and return to selector.",
                curses.color_pair(4) | curses.A_BOLD,
            )
            stdscr.refresh()

            ch = stdscr.getch()
            if ch in (27, ord("q"), ord("Q")):
                stop_event.set()
                break
    except KeyboardInterrupt:
        stop_event.set()

    thread.join()
    with lock:
        result = summary_holder[0]
    assert result is not None
    return result


def run_interactive_selector(
    controller: SolverController,
    solvers: Sequence[BaseSolver],
    initial_solver: BaseSolver | None = None,
    initial_target_runs: int | None = None,
) -> None:
    """Launch the alternate-buffer terminal REPL for selecting and running minigame solvers."""

    def _curses_main(stdscr: curses.window) -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        _init_colors()

        selected_idx = 0
        last_summary: RunSummary | None = None

        if initial_solver is not None:
            for i, s in enumerate(solvers):
                if s.key == initial_solver.key:
                    selected_idx = i
                    break
            last_summary = _run_solver_screen(
                stdscr,
                controller=controller,
                solver=initial_solver,
                target_runs=initial_target_runs,
            )

        while True:
            try:
                selected_idx, chosen_solver = _select_solver_screen(
                    stdscr,
                    solvers=solvers,
                    selected_idx=selected_idx,
                    last_summary=last_summary,
                )
            except KeyboardInterrupt:
                break

            if chosen_solver is None:
                break

            try:
                confirmed, target_runs = _prompt_target_runs(stdscr, chosen_solver)
            except KeyboardInterrupt:
                continue

            if not confirmed:
                continue

            last_summary = _run_solver_screen(
                stdscr,
                controller=controller,
                solver=chosen_solver,
                target_runs=target_runs,
            )

    curses.wrapper(_curses_main)
