"""Pilih dan lampirkan file C++ yang diberikan pengguna."""

from pathlib import Path


EXAMPLE_DIR = Path(__file__).resolve().parent / "cpp"
CPP_EXTENSIONS = {".cpp", ".cc", ".cxx", ".c++"}


def pick_cpp_file(*, parent=None, initial_dir: Path = EXAMPLE_DIR) -> Path | None:
    # CLI yang menerima lokasi file tetap bisa jalan tanpa Tkinter.
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        raise OSError("Jendela pemilih file tidak tersedia.") from None

    root = None
    try:
        if parent is None:
            root = parent = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            parent=parent,
            title="Pilih file C++ yang mau diperiksa",
            initialdir=str(initial_dir),
            filetypes=[("File C++", ("*.cpp", "*.cc", "*.cxx", "*.c++"))],
        )
    except tk.TclError:
        raise OSError("Jendela pemilih file tidak bisa dibuka.") from None
    finally:
        if root is not None:
            root.destroy()
    return Path(selected) if selected else None


def file_question(source: Path, question: str = "") -> str:
    code = source.read_text(encoding="utf-8-sig")
    question = question or "Periksa kode C++ ini, jelaskan masalahnya, dan sarankan perbaikan bila perlu."
    return f"{question}\n\n```cpp\n{code}\n```"
