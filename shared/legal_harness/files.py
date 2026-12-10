"""Private text output for benchmark traces, which can contain case facts."""

import gzip
import os
from contextlib import contextmanager
from io import TextIOWrapper


def private_text_output(path):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        if os.name == 'posix':
            os.fchmod(descriptor, 0o600)
        return os.fdopen(descriptor, 'w', encoding='utf-8')
    except BaseException:
        os.close(descriptor)
        raise


@contextmanager
def private_gzip_text_output(path, *, append=False):
    flags = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    flags |= os.O_APPEND if append else os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "ab" if append else "wb") as stream:
        with gzip.GzipFile(fileobj=stream, mode="wb") as compressed:
            with TextIOWrapper(compressed, encoding="utf-8") as text:
                yield text
