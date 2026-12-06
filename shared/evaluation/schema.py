from functools import lru_cache
from importlib.resources import files

from jsonschema import Draft202012Validator

from .storage import strict_json


def require_text(value, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: expected a non-blank string")
    return value


@lru_cache
def load_schema(package: str, name: str) -> dict:
    definition = strict_json(files(package).joinpath("schemas", f"{name}.schema.json").read_text("utf-8"))
    Draft202012Validator.check_schema(definition)
    return definition
