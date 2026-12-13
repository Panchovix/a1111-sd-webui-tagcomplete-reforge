import os
from pathlib import Path

from modules import scripts, shared


def _iter_raw_dirs(raw, split_delimiters: bool = False):
    if raw is None:
        return
    if isinstance(raw, Path):
        s = str(raw).strip()
        if s:
            yield s
        return
    if isinstance(raw, str):
        if not split_delimiters:
            s = raw.strip()
            if s:
                yield s
            return
        for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
                s = s[1:-1].strip()
            if not s:
                continue
            expanded = os.path.expanduser(os.path.expandvars(s))
            if "," in s and not os.path.exists(expanded):
                for part in s.split(","):
                    p = part.strip().strip('"').strip("'").strip()
                    if p:
                        yield os.path.expanduser(os.path.expandvars(p))
            else:
                yield expanded
        return
    if isinstance(raw, (list, tuple, set)):
        for item in raw:
            yield from _iter_raw_dirs(item, split_delimiters=split_delimiters)


def _dedupe_paths(candidates) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for raw in candidates:
        if not raw:
            continue
        p = Path(os.path.expanduser(os.path.expandvars(str(raw)))).absolute()
        real = os.path.realpath(str(p))
        if real not in seen:
            seen.add(real)
            out.append(p)
    return out


def _first_cmd_path(attr: str) -> Path | None:
    vals = list(_iter_raw_dirs(getattr(shared.cmd_opts, attr, None)))
    if not vals:
        return None
    return Path(vals[0]).absolute()

try:
    from modules.paths import extensions_dir, script_path

    # Webui root path
    FILE_DIR = Path(script_path).absolute()

    # The extension base path
    EXT_PATH = Path(extensions_dir).absolute()
except ImportError:
    # Webui root path
    FILE_DIR = Path().absolute()
    # The extension base path
    EXT_PATH = FILE_DIR.joinpath("extensions").absolute()

# Tags base path
TAGS_PATH = Path(scripts.basedir()).joinpath("tags").absolute()

# The path to the folder containing the wildcards and embeddings
try: # SD.Next
    WILDCARD_PATH = Path(shared.opts.wildcards_dir).absolute()
except Exception: # A1111
    WILDCARD_PATH = FILE_DIR.joinpath("scripts/wildcards").absolute()
EMB_PATH = _first_cmd_path("embeddings_dir") or FILE_DIR.joinpath("embeddings").absolute()

# Forge Classic detection
try:
    from modules_forge.forge_version import version as forge_version
    IS_FORGE_CLASSIC = forge_version == "classic"
except ImportError:
    IS_FORGE_CLASSIC = False

# Forge Classic skips it
if not IS_FORGE_CLASSIC:
    try:
        HYP_PATH = _first_cmd_path("hypernetwork_dir")
    except (AttributeError, TypeError):
        HYP_PATH = None
else:
    HYP_PATH = None


def get_lora_dirs() -> list[Path]:
    candidates: list[str] = []
    cmd_opts = getattr(shared, "cmd_opts", None)
    if cmd_opts is not None:
        candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "lora_dir", None)))
        candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "lora_dirs", None)))

    opts = getattr(shared, "opts", None)
    if opts is not None:
        opts_data = getattr(opts, "data", None)
        if isinstance(opts_data, dict):
            candidates.extend(_iter_raw_dirs(opts_data.get("extra_lora_dirs", ""), split_delimiters=True))
        candidates.extend(_iter_raw_dirs(getattr(opts, "extra_lora_dirs", ""), split_delimiters=True))

    try:
        from modules import model_dirs
        if hasattr(model_dirs, "lora_dirs"):
            candidates.extend(_iter_raw_dirs(model_dirs.lora_dirs()))
    except Exception:
        pass

    return _dedupe_paths(candidates)


def get_lyco_dirs() -> list[Path]:
    candidates: list[str] = []
    cmd_opts = getattr(shared, "cmd_opts", None)
    if cmd_opts is not None:
        backcompat = list(_iter_raw_dirs(getattr(cmd_opts, "lyco_dir_backcompat", None)))
        if backcompat:
            candidates.extend(backcompat)
        else:
            candidates.extend(_iter_raw_dirs(getattr(cmd_opts, "lyco_dir", None)))
    return _dedupe_paths(candidates)


LORA_PATHS = get_lora_dirs()
LORA_PATH = LORA_PATHS[0] if LORA_PATHS else None

LYCO_PATHS = get_lyco_dirs()
LYCO_PATH = LYCO_PATHS[0] if LYCO_PATHS else None


def find_ext_wildcard_paths():
    """Returns the path to the extension wildcards folder"""
    found = list(EXT_PATH.glob("*/wildcards/"))
    # Try to find the wildcard path from the shared opts
    try:
        from modules.shared import opts
    except ImportError:  # likely not in an a1111 context
        opts = None

    # Append custom wildcard paths
    custom_paths = [
        getattr(shared.cmd_opts, "wildcards_dir", None),    # Cmd arg from the wildcard extension
        getattr(opts, "wildcard_dir", None),                # Custom path from sd-dynamic-prompts
    ]
    for path in [Path(p).absolute() for p in custom_paths if p is not None]:
        if path.exists():
            found.append(path)

    return found


# The path to the extension wildcards folder
WILDCARD_EXT_PATHS = find_ext_wildcard_paths()

# The path to the temporary files
# In the webui root, on windows it exists by default, on linux it doesn't
STATIC_TEMP_PATH = FILE_DIR.joinpath("tmp").absolute()
TEMP_PATH = TAGS_PATH.joinpath("temp").absolute()  # Extension specific temp files

# Make sure these folders exist
if not TEMP_PATH.exists():
    TEMP_PATH.mkdir()
if not STATIC_TEMP_PATH.exists():
    STATIC_TEMP_PATH.mkdir()
