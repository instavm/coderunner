"""Supply trusted helpers inside run_python, including on older sandbox images."""

import ast
from pathlib import Path

MEDIA = Path(__file__).with_name("media.py")
PDF = Path(__file__).with_name("pdf_forms.py")
MODULES = {"cr_media": MEDIA, "cr_pdf": PDF}
MEDIA_API = (
    "import cr_media. Functions: probe(path), transcode(source, destination, *, speed=1, start=0, "
    "duration=None, size=None, subtitles=None, mute=False, crf=21) creates a new MP4 with audio "
    "and pitch preserved. Times are source seconds, size is (width, height), subtitles is an SRT path. "
    "remove_tones(source, destination, frequencies) subtracts a list of steady tones in Hz from a 16-bit PCM WAV. "
    "clean_photo(source, destination) removes place, camera, dates and comments from a JPEG or PNG without recompressing it."
)
PDF_API = (
    "import cr_pdf. Functions: compress(source, destination) losslessly or ocr(source, destination, *, language='eng') to add searchable "
    "text to scans. Both check page appearance. fields(source) lists text fields. "
    "fill_form(source, destination, values, flatten=False) fills and verifies them. "
    "For plain text PDFs, lines(source) lists strings. edit_lines(source, destination, replacements) "
    "replaces unique whole lines by dict, '' removes a line permanently. "
    "stamp(source, destination, *, text=None, image=None, at='bottom center', after=None, size=None, pages=None, opacity=1, angle=0) "
    "puts a line of text or a picture on pages: page numbers ({page} and {pages} in text), a signature, a logo, a watermark. "
    "at is a place or (x, y) points from the lower left. after='Signed:' puts it on the same line, right behind those words. "
    "size is a font size or (width, height), pages numbers from 1. "
    "clean(source, destination) removes author, title, dates and XMP."
)


def with_helpers(code: str) -> str:
    """Return source for the VM. Neither imports nor generated code run on the host."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, RecursionError, ValueError):
        return code
    names = set()
    dynamic_lookup = False
    literals = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names.add(node.module)
        elif isinstance(node, ast.Call):
            fn = node.func
            method = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
            if method in ("__import__", "import_module", "find_spec"):
                dynamic_lookup = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in MODULES:
            literals.add(node.value)
    # A model may probe availability before importing by name. Restrict this
    # to bundled modules, including a literal name assigned to a variable.
    if dynamic_lookup:
        names.update(literals)
    sources = {
        k: path.read_text(encoding="utf-8") for k, path in MODULES.items() if k in names
    }
    if not sources:
        return code
    # Keep caller line numbers and future imports intact.
    return f"""def _cr_load_helpers():
    import importlib.machinery, linecache, sys, types
    for name, source in {sources!r}.items():
        module = types.ModuleType(name)
        # Expose the same source to inspect as an installed module without
        # writing files, trusting the current directory or importing host code.
        origin = "<coderunner/" + name + ".py>"
        module.__file__ = origin
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, origin=origin)
        linecache.cache[origin] = (len(source), None, source.splitlines(keepends=True), origin)
        exec(compile(source, origin, "exec"), module.__dict__)
        sys.modules[name] = module
_cr_load_helpers()
del _cr_load_helpers
exec(compile({code!r}, "<run_python>", "exec"))
"""
