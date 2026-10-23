import numpy as np
from .validation import require
from .types import Split

class CostEstimator:

    def __init__(self, thresholds, values, information=None):
        self.thresholds = np.asarray(thresholds)
        self.values = np.asarray(values)
        self.information = np.asarray(information) if information is not None else np.tile([0.0, 0.0, 0.0, 1.0], (3, 1))

    @classmethod
    def fit(cls, data):
        require(data['partition'] is Split.META_TRAIN, 'cost fitting never uses validation outcomes')
        thresholds = np.quantile(data['candidate_counts'], [1 / 3, 2 / 3])
        bins = np.searchsorted(thresholds, data['candidate_counts'], side='right')
        fallback = np.median(data['costs'], axis=0)
        values = [np.median(data['costs'][bins == i], axis=0) if (bins == i).any() else fallback for i in range(3)]
        info = data.get('information', np.tile([0.0, 0.0, 0.0, 1.0], (len(bins), 1)))
        fallback_info = np.median(info, axis=0)
        information = [np.median(info[bins == i], axis=0) if (bins == i).any() else fallback_info for i in range(3)]
        return cls(thresholds, values, information)

    def predict(self, candidate_counts):
        return self.values[np.searchsorted(self.thresholds, candidate_counts, side='right')]

    def predict_information(self, candidate_counts):
        return self.information[np.searchsorted(self.thresholds, candidate_counts, side='right')]

    def record(self):
        return {'thresholds': self.thresholds.tolist(), 'values': self.values.tolist(), 'information': self.information.tolist(), 'fit_partition': 'meta_train', 'estimator': 'median by frozen training candidate-count tertile, no validation fit', 'unit': 'total horizon milliseconds', 'information_unit': 'expected deliberate probe count under labeled continuation'}

    @classmethod
    def from_record(cls, row):
        require(row['fit_partition'] == 'meta_train', 'pre-decision estimates bind training provenance')
        return cls(row['thresholds'], row['values'], row.get('information'))
