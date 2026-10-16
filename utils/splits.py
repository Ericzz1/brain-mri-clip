import json


def check_pretraining_splits(paths):
    memberships = {}
    for name, path in paths.items():
        if not path:
            continue
        def unique_object(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError(f"Duplicate JSON key in {name}.")
                obj[key] = value
            return obj
        with open(path, encoding="utf-8") as f:
            records = json.load(f, object_pairs_hook=unique_object)
        if not isinstance(records, dict) or not records:
            raise ValueError(f"Pretraining {name} split must be a non-empty case dictionary.")
        memberships[name] = set(records)
    names = list(memberships)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if memberships[first] & memberships[second]:
                raise ValueError(f"Pretraining case overlap between {first} and {second}.")
    return {name: len(ids) for name, ids in memberships.items()}
