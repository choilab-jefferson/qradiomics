"""qr subcommands."""

from .analyze import analyze
from .anonymize import anonymize
from .config_cmd import config
from .convert import convert
from .delta import delta
from .extract import extract
from .hu_correct import hu_correct
from .lidc import lidc
from .ml import ml
from .pacs import pacs
from .preprocess import preprocess
from .register import register
from .results import results
from .select_cmd import select
from .shape import shape
from .tcia import tcia
from .workflow import workflow

try:
    from .longitudinal import longitudinal
except ImportError:
    longitudinal = None  # type: ignore[assignment]

try:
    from .phi import phi
except ImportError:
    phi = None  # type: ignore[assignment]

__all__ = [
    "analyze",
    "anonymize",
    "config",
    "convert",
    "delta",
    "extract",
    "hu_correct",
    "lidc",
    "ml",
    "pacs",
    "preprocess",
    "register",
    "results",
    "select",
    "shape",
    "tcia",
    "workflow",
]
if longitudinal is not None:
    __all__.append("longitudinal")
if phi is not None:
    __all__.append("phi")
