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

DEFAULT_CLASSES = [
    "gold_mine",
    "elixir_collector",
    "dark_elixir_drill",
    "gold_storage",
    "elixir_storage",
    "dark_elixir_storage",
    "air_defense",
    "town_hall",
    "eagle_artillery",
    "inferno_tower",
    "scattershot",
    "x_bow",
    "monolith",
]
BOX_COLORS = ["#00e676", "#ffab00", "#00b0ff", "#ff4081", "#e040fb", "#ff6e40", "#69f0ae", "#ffd740"]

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
            ("Label images (GUI)", self._open_labeler),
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

    def _open_labeler(self) -> None:
        workspace = Path(self.workspace_var.get().strip() or (Path.home() / "coc_yolo"))
        cocfarm_raw = self.cocfarm_var.get().strip()
        cocfarm = Path(cocfarm_raw) if cocfarm_raw else None
        YoloLabelerWindow(self.root, workspace, cocfarm, self._log)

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


class YoloLabelerWindow(tk.Toplevel):
    """Built-in YOLO bounding-box labeler for screenshots and auto-labels."""

    def __init__(self, parent: tk.Tk, workspace: Path, cocfarm: Path | None, log_fn) -> None:
        super().__init__(parent)
        self.title("COCFARM YOLO Labeler (drag to draw box, right-click box to delete)")
        self.geometry("1120x740")
        self.minsize(900, 560)
        self.workspace = workspace
        self.dataset_dir = workspace / "dataset"
        self.img_dir = self.dataset_dir / "train" / "images"
        self.lbl_dir = self.dataset_dir / "train" / "labels"
        self.cocfarm = cocfarm
        self._log = log_fn

        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.lbl_dir.mkdir(parents=True, exist_ok=True)
        self._import_from_cocfarm_if_empty()

        self.classes = self._load_classes()
        self.images = sorted(p for p in self.img_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        self.index = 0
        self.boxes: list[tuple[int, float, float, float, float]] = []  # (cls, cx, cy, w, h) normalized
        self._photo = None
        self._img_w = 1
        self._img_h = 1
        self._scale = 1.0
        self._drag_start: tuple[int, int] | None = None
        self._drag_rect = None
        self._dirty = False

        self._build_ui()
        if self.images:
            self._load_image(0)
        else:
            self.status_var.set("No images found. Add PNGs to dataset/train/images/ or select COCFARM folder.")

    def _import_from_cocfarm_if_empty(self) -> None:
        existing = list(self.img_dir.glob("*.png")) + list(self.img_dir.glob("*.jpg"))
        if existing or not self.cocfarm:
            return
        copied = 0
        for sub in ("loot_bases", "bases"):
            src_dir = self.cocfarm / "screens" / sub
            if not src_dir.is_dir():
                continue
            for p in sorted(src_dir.glob("*.png")):
                dst = self.img_dir / f"{sub}_{p.name}"
                if not dst.exists():
                    shutil.copy2(p, dst)
                    copied += 1
        if copied:
            self._log(f"[OK] Imported {copied} screenshot(s) from COCFARM/screens into {self.img_dir}")

    def _load_classes(self) -> list[str]:
        yaml_path = self.dataset_dir / "data.yaml"
        if yaml_path.is_file():
            try:
                text = yaml_path.read_text(encoding="utf-8", errors="replace")
                for line in text.splitlines():
                    stripped = line.strip()
                    if stripped.startswith("names:") and "[" in stripped:
                        arr = json.loads(stripped.split("names:", 1)[1].strip())
                        if isinstance(arr, list) and arr:
                            return [str(x) for x in arr]
            except (OSError, json.JSONDecodeError):
                pass
        if self.cocfarm and (self.cocfarm / "models" / "buildings.txt").is_file():
            lines = [ln.strip() for ln in (self.cocfarm / "models" / "buildings.txt").read_text(
                encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if lines:
                return lines
        return list(DEFAULT_CLASSES)

    def _save_data_yaml(self) -> None:
        yaml_path = self.dataset_dir / "data.yaml"
        root_posix = self.dataset_dir.resolve().as_posix()
        yaml_path.write_text(
            f"path: {root_posix}\n"
            "train: train/images\n"
            "val: train/images\n"
            f"nc: {len(self.classes)}\n"
            f"names: {json.dumps(self.classes)}\n",
            encoding="utf-8",
        )

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        ttk.Button(top, text="← Prev (A)", command=lambda: self._step(-1)).pack(side="left", padx=2)
        ttk.Button(top, text="Next (D) →", command=lambda: self._step(1)).pack(side="left", padx=2)
        ttk.Button(top, text="Save (Ctrl+S)", command=self._save_current).pack(side="left", padx=8)
        ttk.Button(top, text="Undo last box (Del)", command=self._delete_last).pack(side="left", padx=2)
        ttk.Button(top, text="Clear boxes", command=self._clear_boxes).pack(side="left", padx=2)
        self.status_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.status_var).pack(side="right", padx=8)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        self.canvas = tk.Canvas(body, bg="#222222", cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._on_down)
        self.canvas.bind("<B1-Motion>", self._on_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_up)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<Configure>", lambda _: self._redraw())

        side = ttk.LabelFrame(body, text="Classes", padding=6)
        side.pack(side="right", fill="y", padx=(6, 0))
        self.class_list = tk.Listbox(side, width=24, exportselection=False)
        self.class_list.pack(fill="y", expand=True)
        for cls in self.classes:
            self.class_list.insert("end", cls)
        if self.classes:
            self.class_list.selection_set(0)

        add_row = ttk.Frame(side, padding=(0, 6, 0, 0))
        add_row.pack(fill="x")
        self.new_class_var = tk.StringVar()
        ttk.Entry(add_row, textvariable=self.new_class_var, width=14).pack(side="left", fill="x", expand=True)
        ttk.Button(add_row, text="+ Add", command=self._add_class).pack(side="left", padx=(4, 0))

        ttk.Label(side, text="Drag: draw box\nRight-click box: delete\nA/D: prev/next", justify="left").pack(
            anchor="w", pady=(8, 0)
        )

        self.bind("<KeyPress-a>", lambda _: self._step(-1))
        self.bind("<KeyPress-d>", lambda _: self._step(1))
        self.bind("<Control-s>", lambda _: self._save_current())
        self.bind("<Delete>", lambda _: self._delete_last())
        self.bind("<BackSpace>", lambda _: self._delete_last())

    def _add_class(self) -> None:
        name = self.new_class_var.get().strip().lower().replace(" ", "_")
        if not name or name in self.classes:
            return
        self.classes.append(name)
        self.class_list.insert("end", name)
        self.class_list.selection_clear(0, "end")
        self.class_list.selection_set(len(self.classes) - 1)
        self.new_class_var.set("")
        self._save_data_yaml()

    def _label_path(self, img_path: Path) -> Path:
        return (self.lbl_dir / img_path.name).with_suffix(".txt")

    def _load_image(self, index: int) -> None:
        if not self.images:
            return
        self.index = max(0, min(index, len(self.images) - 1))
        path = self.images[self.index]
        try:
            self._photo = tk.PhotoImage(file=str(path))
            self._img_w = self._photo.width()
            self._img_h = self._photo.height()
        except tk.TclError:
            self._photo = None
            messagebox.showwarning("Image format", f"Could not display {path.name} (built-in labeler supports PNG).")
            return
        self.boxes = []
        lp = self._label_path(path)
        if lp.is_file():
            for line in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split()
                if len(parts) == 5:
                    try:
                        self.boxes.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
                    except ValueError:
                        continue
        self._dirty = False
        self._redraw()
        self.status_var.set(f"{self.index + 1}/{len(self.images)} · {path.name} · {len(self.boxes)} box(es)")

    def _redraw(self) -> None:
        self.canvas.delete("all")
        if self._photo is None:
            return
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        self._scale = min(cw / self._img_w, ch / self._img_h, 1.0)
        # Keep display simple with PhotoImage integer subsample when needed.
        if self._scale < 0.99:
            step = max(1, int(round(1.0 / self._scale)))
            disp = self._photo.subsample(step, step)
            self._scale = 1.0 / step
        else:
            disp = self._photo
            self._scale = 1.0
        self._disp_photo = disp
        self.canvas.create_image(0, 0, anchor="nw", image=disp)

        for cls, cx, cy, bw, bh in self.boxes:
            x1 = (cx - bw / 2.0) * self._img_w * self._scale
            y1 = (cy - bh / 2.0) * self._img_h * self._scale
            x2 = (cx + bw / 2.0) * self._img_w * self._scale
            y2 = (cy + bh / 2.0) * self._img_h * self._scale
            color = BOX_COLORS[cls % len(BOX_COLORS)]
            label = self.classes[cls] if 0 <= cls < len(self.classes) else f"class_{cls}"
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=2)
            self.canvas.create_text(x1 + 3, max(8, y1 - 8), text=label, anchor="w", fill=color, font=("Consolas", 9, "bold"))

    def _selected_class(self) -> int:
        sel = self.class_list.curselection()
        return int(sel[0]) if sel else 0

    def _on_down(self, event) -> None:
        self._drag_start = (event.x, event.y)
        self._drag_rect = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="#ffffff", width=2)

    def _on_move(self, event) -> None:
        if self._drag_start and self._drag_rect:
            self.canvas.coords(self._drag_rect, self._drag_start[0], self._drag_start[1], event.x, event.y)

    def _on_up(self, event) -> None:
        if not self._drag_start:
            return
        x0, y0 = self._drag_start
        self._drag_start = None
        if self._drag_rect:
            self.canvas.delete(self._drag_rect)
            self._drag_rect = None
        x1, y1 = min(x0, event.x) / self._scale, min(y0, event.y) / self._scale
        x2, y2 = max(x0, event.x) / self._scale, max(y0, event.y) / self._scale
        x1 = max(0.0, min(float(self._img_w), x1))
        y1 = max(0.0, min(float(self._img_h), y1))
        x2 = max(0.0, min(float(self._img_w), x2))
        y2 = max(0.0, min(float(self._img_h), y2))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return
        cx = ((x1 + x2) / 2.0) / self._img_w
        cy = ((y1 + y2) / 2.0) / self._img_h
        bw = (x2 - x1) / self._img_w
        bh = (y2 - y1) / self._img_h
        self.boxes.append((self._selected_class(), cx, cy, bw, bh))
        self._dirty = True
        self._redraw()
        self.status_var.set(f"{self.index + 1}/{len(self.images)} · {self.images[self.index].name} · {len(self.boxes)} box(es) *")

    def _on_right_click(self, event) -> None:
        px, py = event.x / self._scale, event.y / self._scale
        for i in range(len(self.boxes) - 1, -1, -1):
            _, cx, cy, bw, bh = self.boxes[i]
            x1, x2 = (cx - bw / 2.0) * self._img_w, (cx + bw / 2.0) * self._img_w
            y1, y2 = (cy - bh / 2.0) * self._img_h, (cy + bh / 2.0) * self._img_h
            if x1 <= px <= x2 and y1 <= py <= y2:
                self.boxes.pop(i)
                self._dirty = True
                self._redraw()
                self.status_var.set(f"{self.index + 1}/{len(self.images)} · {self.images[self.index].name} · {len(self.boxes)} box(es) *")
                return

    def _delete_last(self) -> None:
        if self.boxes:
            self.boxes.pop()
            self._dirty = True
            self._redraw()

    def _clear_boxes(self) -> None:
        if self.boxes:
            self.boxes.clear()
            self._dirty = True
            self._redraw()

    def _save_current(self) -> None:
        if not self.images:
            return
        path = self.images[self.index]
        lp = self._label_path(path)
        lines = [f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cls, cx, cy, bw, bh in self.boxes]
        lp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        self._save_data_yaml()
        self._dirty = False
        self.status_var.set(f"{self.index + 1}/{len(self.images)} · {path.name} · {len(self.boxes)} box(es) (saved)")
        self._log(f"[OK] Saved {len(self.boxes)} label(s) for {path.name}")

    def _step(self, delta: int) -> None:
        if not self.images:
            return
        if self._dirty:
            self._save_current()
        self._load_image(self.index + delta)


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
