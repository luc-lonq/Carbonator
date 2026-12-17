"""A progress bar in the terminal while a notebook runs through nbconvert, which prints nothing before the end."""
import os
import time


def bar(step, total, elapsed):
    left = elapsed / step * (total - step)
    full = round(30 * step / total)
    text = f"{left // 60:.0f} min {left % 60:02.0f} left" if step < total else f"done in {elapsed // 60:.0f} min {elapsed % 60:02.0f}, running the rest of the notebook..."
    return f"\r   [{'#' * full}{'.' * (30 - full)}] {100 * step // total:3} %  {text}   "


def advance(step, total, start):
    """Call it at every training step. start: time.time() at the beginning."""
    if step % max(1, total // 200) and step != total:
        return
    try:   # the terminal is the one of nbconvert, which started this notebook; opened by hand (VS Code, Jupyter), there is none
        terminal = os.readlink(f"/proc/{os.getppid()}/fd/2")
        if terminal.startswith("/dev/pts/"):
            with open(terminal, "w") as f:
                f.write(bar(step, total, time.time() - start) + "\n" * (step == total))
    except OSError:   # no terminal, or a closed one: training goes on
        pass
