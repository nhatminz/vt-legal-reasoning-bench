"""Shared result scoring for live runs and offline rescoring."""

from .citation_scoring import score_submission

EVALUATION_METRIC = 'lebench_rule_recall_v1'


def update_result_scores(result):
    """Recompute article and document scores from saved gold and submissions."""
    score = score_submission(result['submitted_rule_ids'], result['expected_answer'])
    metrics = result['metrics']
    metrics.update({key: score[key] for key in
                    ('true_positives', 'predicted_count', 'gold_count',
                     'ignored_expected_count', 'scored')})
    for key in ('precision', 'recall', 'f1'):
        if score['scored']:
            metrics[key] = score[key]
        else:
            metrics.pop(key, None)
    if score['scored']:
        metrics['tool_call_efficiency'] = score['f1'] / max(1, metrics.get('work_calls', 0))
    else:
        metrics.pop('tool_call_efficiency', None)
    document = score['document_metrics'].copy()
    if document['scored']:
        document['tool_call_efficiency'] = document['f1'] / max(1, metrics.get('work_calls', 0))
    result.update({'submitted_rule_ids': score['submitted_rule_ids'],
                   'correct_answers': score['correct_answers'],
                   'incorrect_answers': score['incorrect_answers'],
                   'document_metrics': document})
    return result


class ScoreAccumulator:
    """Maintain article and document aggregates without retaining result rows."""

    def __init__(self):
        self.tasks = 0
        self.statuses = {}
        self.tool_calls = self.work_calls = self.retrieval_calls = 0
        self.levels = {level: {'scored_tasks': 0, 'true_positives': 0,
                               'predicted_count': 0, 'gold_count': 0,
                               'precision_sum': 0.0, 'recall_sum': 0.0,
                               'f1_sum': 0.0, 'efficiency_sum': 0.0}
                       for level in ('article', 'document')}

    def add(self, result):
        metrics = result['metrics']
        self.tasks += 1
        status = result['status']
        self.statuses[status] = self.statuses.get(status, 0) + 1
        for key in ('tool_calls', 'work_calls', 'retrieval_calls'):
            setattr(self, key, getattr(self, key) + metrics.get(key, 0))
        for level, values in (('article', metrics),
                              ('document', result.get('document_metrics', {}))):
            if values.get('f1') is None:
                continue
            sums = self.levels[level]
            sums['scored_tasks'] += 1
            for key in ('true_positives', 'predicted_count', 'gold_count'):
                sums[key] += values[key]
            for key, source in (('precision_sum', 'precision'),
                                ('recall_sum', 'recall'), ('f1_sum', 'f1'),
                                ('efficiency_sum', 'tool_call_efficiency')):
                sums[key] += values.get(source, 0.0)

    @staticmethod
    def _level_summary(sums):
        count = sums['scored_tasks']
        result = {key: sums[key] for key in ('scored_tasks', 'true_positives',
                                            'predicted_count', 'gold_count')}
        if not count:
            return result
        tp, predicted, gold = (sums[key] for key in
                               ('true_positives', 'predicted_count', 'gold_count'))
        precision = tp / predicted if predicted else (1.0 if not gold else 0.0)
        recall = tp / gold if gold else (1.0 if not predicted else 0.0)
        result.update({
            'macro_precision': sums['precision_sum'] / count,
            'macro_recall': sums['recall_sum'] / count,
            'macro_f1': sums['f1_sum'] / count,
            'micro_precision': precision,
            'micro_recall': recall,
            'micro_f1': (2 * precision * recall / (precision + recall)
                         if precision + recall else 0.0),
            'mean_tool_call_efficiency': sums['efficiency_sum'] / count,
        })
        return result

    def summary(self):
        article = self._level_summary(self.levels['article'])
        document = self._level_summary(self.levels['document'])
        return {'tasks': self.tasks, 'tool_calls': self.tool_calls,
                'work_calls': self.work_calls,
                'retrieval_calls': self.retrieval_calls,
                **article, 'document_metrics': document,
                'statuses': dict(sorted(self.statuses.items()))}


def aggregate(results):
    accumulator = ScoreAccumulator()
    for result in results:
        accumulator.add(result)
    return accumulator.summary()
