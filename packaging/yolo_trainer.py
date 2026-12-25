"""COCFARM YOLO Trainer GUI: export, auto-label, and fine-tune YOLOv8/v11 models.

Stays tiny by calling the user's installed Python + ``ultralytics`` package
instead of bundling PyTorch (~1.5 GB) inside the executable.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

CREATION_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def find_python() -> str:
    """Return a working external Python executable (never the frozen exe itself)."""
    candidates = ["python", "py", "python3"] if sys.platform == "win32" else ["python3", "python"]
    for cmd in candidates:
        path = shutil.which(cmd)
        if not path:
            continue
        if getattr(sys, "frozen", False) and Path(path).resolve() == Path(sys.executable).resolve():
            continue
        return path
    return "python"


def _run_stream(args: list[str], log_fn, cwd: Path | None = None) -> int:
    log_fn(f"$ {' '.join(args)}")
    try:
        proc = subprocess.Popen(
            args,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATION_FLAGS,
        )
    except OSError as exc:
        log_fn(f"[ERROR] Could not start process: {exc}")
        return 1
    assert proc.stdout is not None
    for line in proc.stdout:
        log_fn(line.rstrip("\r\n"))
    return proc.wait()


class YoloTrainerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("COCFARM YOLO Trainer")
        self.root.geometry("760x600")
        self.root.minsize(660, 500)

        self.python_var = tk.StringVar(value=find_python())
        self.cocfarm_var = tk.StringVar(value="")
        self.workspace_var = tk.StringVar(value=str(Path.home() / "coc_yolo"))
        self.model_var = tk.StringVar(value="")
        self.epochs_var = tk.StringVar(value="25")
        self.imgsz_var = tk.StringVar(value="640")
        self.conf_var = tk.StringVar(value="0.65")
        self._busy = False
        self._buttons: list[ttk.Button] = []

        self._build_ui()

    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}
        top = ttk.LabelFrame(self.root, text="Folders & Model", padding=8)
        top.pack(fill="x", padx=10, pady=(10, 4))
        top.columnconfigure(1, weight=1)

        def add_row(r: int, label: str, var: tk.StringVar, browse_cmd=None, browse_text="Browse…") -> None:
            ttk.Label(top, text=label).grid(row=r, column=0, sticky="w", **pad)
            ttk.Entry(top, textvariable=var).grid(row=r, column=1, sticky="ew", **pad)
            if browse_cmd:
                ttk.Button(top, text=browse_text, command=browse_cmd).grid(row=r, column=2, **pad)

        add_row(0, "Python executable:", self.python_var, self._pick_python)
        add_row(1, "COCFARM folder:", self.cocfarm_var, self._pick_cocfarm)
        add_row(2, "YOLO workspace / dataset:", self.workspace_var, self._pick_workspace)
        add_row(3, "Existing best.pt (optional):", self.model_var, self._pick_model)

        opts = ttk.LabelFrame(self.root, text="Training & Auto-Label Settings", padding=8)
        opts.pack(fill="x", padx=10, pady=4)
        ttk.Label(opts, text="Epochs:").pack(side="left", padx=(4, 2))
        ttk.Entry(opts, textvariable=self.epochs_var, width=6).pack(side="left", padx=(0, 14))
        ttk.Label(opts, text="Image size (imgsz):").pack(side="left", padx=(4, 2))
        ttk.Combobox(opts, textvariable=self.imgsz_var, values=("640", "1024"), width=7, state="readonly").pack(
            side="left", padx=(0, 14)
        )
        ttk.Label(opts, text="Auto-label confidence:").pack(side="left", padx=(4, 2))
        ttk.Entry(opts, textvariable=self.conf_var, width=6).pack(side="left", padx=(0, 14))

        actions = ttk.Frame(self.root, padding=(10, 6))
        actions.pack(fill="x")
        for text, cmd in (
            ("1. Install / Check ultralytics", self._install_ultralytics),
            ("2. Export best.pt → models/", self._export_only),
            ("3. Auto-label screenshots", self._auto_label),
            ("4. Train / Fine-tune + Export", self._train_and_export),
        ):
            btn = ttk.Button(actions, text=text, command=cmd)
            btn.pack(side="left", padx=(0, 6))
            self._buttons.append(btn)

        log_frame = ttk.LabelFrame(self.root, text="Output Log", padding=6)
        log_frame.pack(fill="both", expand=True, padx=10, pady=(4, 10))
        self.log_box = scrolledtext.ScrolledText(log_frame, state="disabled", wrap="word", font=("Consolas", 9))
        self.log_box.pack(fill="both", expand=True)

        self._log("Ready. Note: PyTorch/ultralytics runs via your installed Python (button 1 installs it).")
        self._log("Quick start with JawadAhmadKhan04/COC: select best.pt + COCFARM folder, then click button 2.")

    def _log(self, msg: str) -> None:
        def append() -> None:
            self.log_box.configure(state="normal")
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

        self.root.after(0, append)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.root.after(0, lambda: [b.configure(state=state) for b in self._buttons])

    def _run_bg(self, fn) -> None:
        if self._busy:
            return
        self._set_busy(True)

        def wrap() -> None:
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                self._log(f"[ERROR] {exc}")
            finally:
                self._set_busy(False)

        threading.Thread(target=wrap, daemon=True).start()

    def _pick_python(self) -> None:
        p = filedialog.askopenfilename(title="Select python.exe", filetypes=[("Python", "python*.exe"), ("All", "*.*")])
        if p:
            self.python_var.set(p)

    def _pick_cocfarm(self) -> None:
        p = filedialog.askdirectory(title="Select COCFARM folder (where COCFARM.exe is)")
        if p:
            self.cocfarm_var.set(p)

    def _pick_workspace(self) -> None:
        p = filedialog.askdirectory(title="Select YOLO workspace / dataset folder")
        if p:
            self.workspace_var.set(p)

    def _pick_model(self) -> None:
        p = filedialog.askopenfilename(title="Select best.pt", filetypes=[("PyTorch YOLO", "*.pt"), ("All", "*.*")])
        if p:
            self.model_var.set(p)

    def _require_cocfarm(self) -> Path | None:
        raw = self.cocfarm_var.get().strip()
        if not raw or not Path(raw).is_dir():
            messagebox.showwarning("Missing folder", "Please select a valid COCFARM folder first.")
            return None
        return Path(raw)

    def _require_model(self) -> Path | None:
        raw = self.model_var.get().strip()
        if not raw or not Path(raw).is_file():
            messagebox.showwarning("Missing model", "Please select an existing best.pt file first.")
            return None
        return Path(raw)

    def _py(self) -> str:
        return self.python_var.get().strip() or "python"

    def _install_ultralytics(self) -> None:
        def work() -> None:
            self._log("Checking / installing ultralytics...")
            code = _run_stream([self._py(), "-c", "import ultralytics; print('ultralytics OK:', ultralytics.__version__)"], self._log)
            if code == 0:
                self._log("[OK] ultralytics is already installed.")
                return
            self._log("Installing ultralytics via pip (this may take a few minutes)...")
            code = _run_stream([self._py(), "-m", "pip", "install", "--upgrade", "ultralytics"], self._log)
            self._log("[OK] Installed." if code == 0 else f"[ERROR] pip exited with code {code}.")

        self._run_bg(work)

    def _export_pt(self, pt_path: Path, cocfarm_dir: Path, imgsz: int) -> bool:
        models_dir = cocfarm_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        code_str = (
            "from ultralytics import YOLO; "
            f"m = YOLO(r'{pt_path}'); "
            f"open(r'{models_dir / 'buildings.txt'}', 'w', encoding='utf-8').write('\\n'.join(m.names.values()) + '\\n'); "
            f"out = m.export(format='onnx', imgsz={imgsz}); "
            "print('EXPORTED:', out)"
        )
        rc = _run_stream([self._py(), "-c", code_str], self._log)
        if rc != 0:
            self._log(f"[ERROR] Export failed (exit {rc}).")
            return False
        exported = pt_path.with_suffix(".onnx")
        if exported.is_file():
            target = models_dir / "buildings.onnx"
            shutil.copy2(exported, target)
            meta = models_dir / "buildings.json"
            meta.write_text(json.dumps({"imgsz": imgsz, "conf": 0.35, "iou": 0.45}, indent=2), encoding="utf-8")
            self._log(f"[OK] Copied {target}")
            self._log(f"[OK] Wrote {models_dir / 'buildings.txt'} and {meta}")
            return True
        self._log(f"[WARNING] Could not find {exported} after export.")
        return False

    def _export_only(self) -> None:
        cocfarm = self._require_cocfarm()
        pt = self._require_model()
        if not cocfarm or not pt:
            return
        imgsz = int(self.imgsz_var.get() or "640")
        self._run_bg(lambda: self._export_pt(pt, cocfarm, imgsz))

    def _auto_label(self) -> None:
        cocfarm = self._require_cocfarm()
        pt = self._require_model()
        if not cocfarm or not pt:
            return
        workspace = Path(self.workspace_var.get().strip() or (Path.home() / "coc_yolo"))
        conf = float(self.conf_var.get().strip() or "0.65")
        imgsz = int(self.imgsz_var.get() or "640")

        def work() -> None:
            out_img = workspace / "dataset" / "train" / "images"
            out_lbl = workspace / "dataset" / "train" / "labels"
            out_img.mkdir(parents=True, exist_ok=True)
            out_lbl.mkdir(parents=True, exist_ok=True)
            sources = [cocfarm / "screens" / "loot_bases", cocfarm / "screens" / "bases"]
            images: list[Path] = []
            for src in sources:
                if src.is_dir():
                    images.extend(sorted(src.glob("*.png")))
            if not images:
                self._log("[WARNING] No PNG screenshots found in screens/loot_bases/ or screens/bases/.")
                return
            self._log(f"Auto-labeling {len(images)} screenshot(s) at conf>={conf}...")
            script = (
                "import shutil, json; from pathlib import Path; from ultralytics import YOLO; "
                f"m = YOLO(r'{pt}'); "
                f"imgs = {[str(p) for p in images]!r}; "
                f"out_img = Path(r'{out_img}'); out_lbl = Path(r'{out_lbl}'); "
                "saved = 0\n"
                "for src in imgs:\n"
                "    p = Path(src)\n"
                f"    res = m.predict(source=str(p), imgsz={imgsz}, conf={conf}, verbose=False)[0]\n"
                "    lines = []\n"
                "    if res.boxes is not None and len(res.boxes):\n"
                "        for b in res.boxes:\n"
                "            cls = int(b.cls[0].item())\n"
                "            x, y, w, h = b.xywhn[0].tolist()\n"
                "            lines.append(f'{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}')\n"
                "    if not lines:\n"
                "        continue\n"
                "    name = f'{p.parent.name}_{p.name}'\n"
                "    shutil.copy2(p, out_img / name)\n"
                "    (out_lbl / name).with_suffix('.txt').write_text('\\n'.join(lines) + '\\n', encoding='utf-8')\n"
                "    saved += 1\n"
                "print(f'[OK] Auto-labeled {saved} screenshot(s).')\n"
                f"yaml_path = Path(r'{workspace / 'dataset' / 'data.yaml'}')\n"
                "if not yaml_path.is_file():\n"
                "    names = [m.names[i] for i in sorted(m.names)]\n"
                "    root_posix = yaml_path.parent.resolve().as_posix()\n"
                "    yaml_path.write_text(f'path: {root_posix}\\ntrain: train/images\\nval: train/images\\nnc: {len(names)}\\nnames: ' + json.dumps(names) + '\\n', encoding='utf-8')\n"
                "    print(f'[OK] Created {yaml_path}')\n"
            )
            rc = _run_stream([self._py(), "-c", script], self._log)
            if rc != 0:
                self._log(f"[ERROR] Auto-labeling exited with code {rc}.")

        self._run_bg(work)

    def _train_and_export(self) -> None:
        cocfarm = self._require_cocfarm()
        if not cocfarm:
            return
        workspace = Path(self.workspace_var.get().strip() or (Path.home() / "coc_yolo"))
        data_yaml = workspace / "dataset" / "data.yaml"
        if not data_yaml.is_file():
            messagebox.showwarning(
                "Missing data.yaml",
                f"Could not find {data_yaml}.\n\nExtract a YOLOv8 dataset from Roboflow into:\n{workspace / 'dataset'}\nor run Auto-label first.",
            )
            return
        base_pt = self.model_var.get().strip() or "yolov8n.pt"
        epochs = int(self.epochs_var.get().strip() or "25")
        imgsz = int(self.imgsz_var.get().strip() or "640")

        def work() -> None:
            project_dir = workspace / "runs"
            self._log(f"Starting training: model={base_pt}, epochs={epochs}, imgsz={imgsz}...")
            rc = _run_stream(
                [
                    self._py(), "-m", "ultralytics", "detect", "train",
                    f"model={base_pt}",
                    f"data={data_yaml}",
                    f"epochs={epochs}",
                    f"imgsz={imgsz}",
                    f"project={project_dir}",
                    "name=cocfarm",
                    "exist_ok=True",
                ],
                self._log,
                cwd=data_yaml.parent,
            )
            if rc != 0:
                self._log(f"[ERROR] Training failed (exit {rc}).")
                return
            trained_pt = project_dir / "cocfarm" / "weights" / "best.pt"
            if not trained_pt.is_file():
                self._log(f"[ERROR] Trained weights not found at {trained_pt}.")
                return
            self._log(f"[OK] Trained weights: {trained_pt}")
            self.root.after(0, lambda: self.model_var.set(str(trained_pt)))
            self._export_pt(trained_pt, cocfarm, imgsz)

        self._run_bg(work)


def main() -> None:
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista" if sys.platform == "win32" else "clam")
    except tk.TclError:
        pass
    YoloTrainerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
