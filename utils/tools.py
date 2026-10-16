import numpy as np
import json


class NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.float32, np.float64)):
            return float(o)
        if isinstance(o, (np.int32, np.int64, np.uint8)):
            return int(o)
        return super().default(o)


def serialize_json(results_json):
    return json.loads(json.dumps(results_json, cls=NumpyEncoder))



def get_score_source(metrics_cfg, default=None):
    """Return the configured classification score source."""
    if metrics_cfg is None:
        return default
    if isinstance(metrics_cfg, dict):
        source = metrics_cfg.get("score_source", default)
    else:
        source = getattr(metrics_cfg, "score_source", default)
    if source is None:
        return None
    if source not in ("probability", "similarity"):
        raise ValueError("metrics.score_source must be probability or similarity.")
    return source


def needs_similarity_metrics(metrics_cfg):
    """Whether zero-shot similarity scores are required by the configured metrics."""
    source = get_score_source(metrics_cfg, "")
    best = metrics_cfg.get("best", "") if isinstance(metrics_cfg, dict) else getattr(metrics_cfg, "best", "")
    return source == "similarity" or str(best).startswith("zeroshot_")
