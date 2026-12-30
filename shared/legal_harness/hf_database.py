"""Read the published document corpus and search its title-only FAISS index."""

import gzip
import itertools
from datetime import date, datetime

import faiss
import numpy as np
from tqdm import tqdm


from shared.evaluation.storage import strict_json

from .corpus import corpus_manifest, require_corpus, shard_paths
from .harness import ToolArgumentError


def _date(value):
    if value is None or value == '':
        return None
    if not isinstance(value, str):
        raise ValueError('Invalid source date')
    for fmt in ('%d/%m/%Y', '%Y-%m-%d'):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            pass
    raise ValueError('Invalid source date')


class HFDocumentDatabase:
    def __init__(self, directory, embedder, *, search_threads=1):
        self.directory = require_corpus(directory)
        self.manifest = corpus_manifest(self.directory)
        self.embedder = embedder
        self.search_threads = search_threads
        self.shards = shard_paths(self.directory, self.manifest)
        self.shard_rows = self.manifest['shard_rows']
        self.ids, self.titles, self.positions = [], [], {}
        with (self.directory / 'id_map.jsonl').open(encoding='utf-8') as stream:
            for position, line in enumerate(tqdm(stream, total=self.manifest['rows'],
                                                  desc='Loading document IDs', unit='doc')):
                item = strict_json(line)
                if not isinstance(item, dict) or type(item.get('id')) not in {str, int} or not str(item['id']).strip():
                    raise ValueError(f'Invalid corpus ID at row {position + 1}')
                if item.get('title') is not None and not isinstance(item['title'], str):
                    raise ValueError(f'Invalid corpus title at row {position + 1}')
                identifier = str(item['id'])
                if identifier in self.positions:
                    raise ValueError(f'Duplicate document id: {identifier}')
                self.positions[identifier] = position
                self.ids.append(identifier)
                self.titles.append(item.get('title'))
        if len(self.ids) != self.manifest['rows']:
            raise ValueError('ID map row count differs from manifest')
        self.index = faiss.read_index(str(self.directory / 'index.faiss'))
        if self.index.ntotal != len(self.ids) or self.index.d != self.manifest['dimension']:
            raise ValueError('FAISS index, ID map, and manifest do not align')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        del self.index

    def _row(self, rule_id):
        position = self.positions.get(str(rule_id))
        if position is None:
            raise ToolArgumentError('Unknown rule_id')
        shard, offset = divmod(position, self.shard_rows)
        path = self.shards[shard]
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            line = next(itertools.islice(stream, offset, offset + 1), None)
        if line is None:
            raise ValueError(f'Data shard is shorter than ID map: {path}')
        row = strict_json(line)
        if not isinstance(row, dict) or str(row.get('id')) != self.ids[position]:
            raise ValueError(f'Data shard and ID map disagree at position {position}')
        return row

    def search(self, query, top_k=5):
        if not isinstance(query, str) or not query.strip() or len(query) > 4096:
            raise ToolArgumentError('query must be nonempty text of at most 4096 characters')
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ToolArgumentError('top_k must be between 1 and 20')
        prefix = self.manifest.get('query_prefix', 'query: ')
        vector = np.asarray(self.embedder.embed([prefix + query]), dtype=np.float32)
        if vector.ndim != 2 or vector.shape[0] != 1 or vector.shape[1] < self.index.d:
            raise ValueError('Invalid query embedding shape')
        vector = np.ascontiguousarray(vector[:, :self.index.d])
        if not np.isfinite(vector).all() or not np.any(vector):
            raise ValueError('Invalid query embedding values')
        faiss.normalize_L2(vector)
        # A BaseManager serves different worker connections on different threads.
        faiss.omp_set_num_threads(self.search_threads)
        _, positions = self.index.search(vector, min(top_k, self.index.ntotal))
        return [{'id': self.ids[int(pos)], 'title': self.titles[int(pos)]}
                for pos in positions[0] if pos >= 0]

    def get(self, rule_id):
        row = self._row(rule_id)
        return {'rule_id': str(row['id']), 'full_content': row.get('full_content')}

    def check_relationship(self, rule_id):
        row = self._row(rule_id)
        return {'rule_id': str(row['id']), 'relationships': row.get('relationships')}

    def check_validity(self, rule_id, start, end):
        row = self._row(rule_id)
        try:
            left, right = date.fromisoformat(start), date.fromisoformat(end)
        except (TypeError, ValueError) as exc:
            raise ToolArgumentError('start and end must be ISO YYYY-MM-DD dates') from exc
        if left > right:
            raise ToolArgumentError('start must be on or before end')
        raw_effective, raw_expiration = row.get('ngay_co_hieu_luc'), row.get('ngay_het_hieu_luc')
        try:
            effective, expiration = _date(raw_effective), _date(raw_expiration)
        except ValueError:
            effective = expiration = None
            status = 'unknown'
        else:
            if effective and expiration and expiration < effective:
                status = 'unknown'
            elif effective and right < effective or expiration and left >= expiration:
                status = 'invalid'
            elif effective and left < effective <= right or expiration and left < expiration <= right:
                status = 'partially_valid'
            elif effective and effective <= left and (expiration is None or right < expiration):
                status = 'valid'
            else:
                status = 'unknown'
        return {'rule_id': str(row['id']), 'start': start, 'end': end, 'status': status,
                'ngay_co_hieu_luc': raw_effective, 'ngay_het_hieu_luc': raw_expiration}
