"""The corpus proxy loads one FAISS index for all sample workers."""

from multiprocessing.managers import BaseManager


def _make_corpus_database(directory, embedding_options, search_threads):
    from .embedding import APIEmbedder
    from .hf_database import HFDocumentDatabase

    return HFDocumentDatabase(directory, APIEmbedder(**embedding_options), search_threads=search_threads)


class CorpusManager(BaseManager):
    pass


CorpusManager.register("database", callable=_make_corpus_database,
                       exposed=("search", "get", "check_validity", "check_relationship"))
