"""COCFARM migration helper: copies user data from an old COCFARM folder to a new one.

Copies settings, profiles, instances, attack history, setups, and custom
templates (without overwriting newer bundled templates by default).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

DATA_FILES = (
    "farmbot.toml",
    "attacks.csv",
    "attacks-totals.json",
    "attack_setups.json",
    "onboarding.json",
    "modes.json",
    "update.json",
)
MERGE_DIRS = ("profiles", "instances")
TEMPLATE_DIR = "templates"


def _is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _cocfarm_running() -> bool:
    if sys.platform != "win32":
        return False
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq COCFARM.exe", "/NH"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout or ""
        return "cocfarm.exe" in out.lower()
    except (OSError, subprocess.SubprocessError):
        return False


def migrate(old_dir: Path, new_dir: Path, overwrite_templates: bool = False,
            copy_logs: bool = False, log_fn=print) -> tuple[int, int]:
    """Copy COCFARM user data from ``old_dir`` into ``new_dir``.

    Returns ``(copied_files, skipped_files)``.
    """
    old_dir = old_dir.resolve()
    new_dir = new_dir.resolve()
    if not old_dir.is_dir():
        raise ValueError(f"Old folder does not exist: {old_dir}")
    if not new_dir.is_dir():
        raise ValueError(f"New folder does not exist: {new_dir}")
    if old_dir == new_dir:
        raise ValueError("Old and new folders are identical.")
    if _is_inside(new_dir, old_dir):
        raise ValueError("New folder cannot be inside the old folder.")

    copied = skipped = 0

    def copy_file(src: Path, dst: Path, overwrite: bool = True) -> None:
        nonlocal copied, skipped
        if dst.exists() and not overwrite:
            skipped += 1
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1

    def copy_tree(src_root: Path, dst_root: Path, overwrite: bool = True) -> None:
        if not src_root.is_dir():
            return
        for src in sorted(src_root.rglob("*")):
            if not src.is_file():
                continue
            rel = src.relative_to(src_root)
            copy_file(src, dst_root / rel, overwrite=overwrite)

    # 1. Core user data files
    for name in DATA_FILES:
        src = old_dir / name
        if src.is_file():
            copy_file(src, new_dir / name, overwrite=True)
            log_fn(f"[OK] Copied {name}")

    # 2. Root-level profile/village/army/modes files if present
    for suffix in (".village.json", ".army.json", ".upgradable.json", ".obstacles.json", ".raids.json", ".modes.json"):
        for src in sorted(old_dir.glob(f"*{suffix}")):
            if src.is_file():
                copy_file(src, new_dir / src.name, overwrite=True)
                log_fn(f"[OK] Copied {src.name}")

    # 3. Profiles & instances (merge, overwrite matching user files)
    for folder in MERGE_DIRS:
        src = old_dir / folder
        if src.is_dir():
            before = copied
            copy_tree(src, new_dir / folder, overwrite=True)
            log_fn(f"[OK] Merged {folder}/ ({copied - before} file(s))")

    # 4. Templates (add missing custom pictures by default; don't downgrade official ones)
    src_tpl = old_dir / TEMPLATE_DIR
    if src_tpl.is_dir():
        before_c, before_s = copied, skipped
        copy_tree(src_tpl, new_dir / TEMPLATE_DIR, overwrite=overwrite_templates)
        log_fn(f"[OK] Templates: {copied - before_c} copied, {skipped - before_s} kept from new version")

    # 5. Optional logs/screens
    if copy_logs:
        for folder in ("logs", "screens"):
            src = old_dir / folder
            if src.is_dir():
                before = copied
                copy_tree(src, new_dir / folder, overwrite=False)
                log_fn(f"[OK] Merged {folder}/ ({copied - before} file(s))")

    log_fn(f"\nDone: {copied} file(s) copied, {skipped} skipped.")
    return copied, skipped


class HelperApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("COCFARM Helper — Copy Data to New Version")
        self.geometry("640x430")
        self.minsize(560, 380)

        frame = ttk.Frame(self, padding=14)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text="Old COCFARM folder (current version):").grid(row=0, column=0, sticky="w")
        self.old_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.old_var).grid(row=1, column=0, sticky="ew", padx=(0, 8), pady=(2, 10))
        ttk.Button(frame, text="Browse...", command=lambda: self._pick(self.old_var)).grid(row=1, column=1, pady=(2, 10))

        ttk.Label(frame, text="New COCFARM folder (freshly extracted):").grid(row=2, column=0, sticky="w")
        self.new_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.new_var).grid(row=3, column=0, sticky="ew", padx=(0, 8), pady=(2, 10))
        ttk.Button(frame, text="Browse...", command=lambda: self._pick(self.new_var)).grid(row=3, column=1, pady=(2, 10))

        self.overwrite_tpl = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            frame,
            text="Overwrite existing templates/ files (off = keep new release templates, copy only missing ones)",
            variable=self.overwrite_tpl,
        ).grid(row=4, column=0, columnspan=2, sticky="w", pady=(0, 4))

        self.copy_logs = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            frame,
            text="Also copy logs/ and screens/",
            variable=self.copy_logs,
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=(0, 10))

        btn_row = ttk.Frame(frame)
        btn_row.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        self.run_btn = ttk.Button(btn_row, text="Copy Data Now", command=self._run)
        self.run_btn.pack(side=tk.LEFT)
        ttk.Button(btn_row, text="Close", command=self.destroy).pack(side=tk.RIGHT)

        self.log_box = scrolledtext.ScrolledText(frame, height=12, state="disabled", wrap=tk.WORD)
        self.log_box.grid(row=7, column=0, columnspan=2, sticky="nsew")

        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(7, weight=1)

        if _cocfarm_running():
            self._log("[WARN] COCFARM.exe is currently running. Close it before copying!")

    def _pick(self, var: tk.StringVar) -> None:
        chosen = filedialog.askdirectory(initialdir=var.get() or None)
        if chosen:
            var.set(chosen)

    def _log(self, msg: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert(tk.END, msg + "\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state="disabled")
        self.update_idletasks()

    def _run(self) -> None:
        old_text = self.old_var.get().strip()
        new_text = self.new_var.get().strip()
        if not old_text or not new_text:
            messagebox.showwarning("COCFARM Helper", "Please select both the old and the new COCFARM folder.")
            return
        if _cocfarm_running():
            if not messagebox.askyesno(
                "COCFARM.exe running",
                "COCFARM.exe seems to be running.\nCopy anyway?",
            ):
                return
        self.run_btn.configure(state="disabled")
        self._log("--- Starting copy ---")
        try:
            copied, skipped = migrate(
                Path(old_text),
                Path(new_text),
                overwrite_templates=self.overwrite_tpl.get(),
                copy_logs=self.copy_logs.get(),
                log_fn=self._log,
            )
            messagebox.showinfo(
                "COCFARM Helper",
                f"Done!\n\nCopied: {copied} file(s)\nSkipped: {skipped} file(s)",
            )
        except Exception as exc:
            self._log(f"[ERROR] {exc}")
            messagebox.showerror("COCFARM Helper", str(exc))
        finally:
            self.run_btn.configure(state="normal")


def main() -> int:
    app = HelperApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
