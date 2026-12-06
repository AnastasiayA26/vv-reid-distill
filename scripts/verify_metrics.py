"""Recompute the main retrieval table from archived embeddings, without training."""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'saved_embeddings/'


def verify(archive_path):
    with (ROOT / 'reports/eval_v2/summary_v2.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['protocol'] == 'open107_video5']
    with ZipFile(archive_path) as archive:
        def read(name):
            return archive.read(PREFIX + name)

        index = json.loads(read('index.json'))
        labels = np.array(index['labels'])
        positions = {path: i for i, path in enumerate(index['paths'])}
        protocol = json.loads(read('protocols.json'))['open107_video5']
        gallery = [positions[path] for path in protocol['support']]
        queries = [positions[path] for path in protocol['query']]
        if set(queries).intersection(gallery) or len(queries) != 1862:
            raise ValueError('Unexpected support/query split')
        for row in rows:
            vectors = np.load(io.BytesIO(read('emb_' + row['run'] + '.npy')), allow_pickle=False)
            scores = vectors[queries] @ vectors[gallery].T
            order = np.argsort(-scores, axis=1, kind='stable')
            hits = labels[gallery][order] == labels[queries, None]
            precision = np.cumsum(hits, axis=1) / np.arange(1, len(gallery) + 1)
            ap = (precision * hits).sum(axis=1) / hits.sum(axis=1)
            actual = [hits[:, 0].mean(), hits[:, :5].any(axis=1).mean(), ap.mean()]
            expected = [float(row[key]) for key in ('R1', 'R5', 'mAP')]
            # Allow for differences between float32 matrix-multiplication backends.
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5, err_msg=row['run'])
            print(f"{row['run']:23} R@1 {actual[0]:.4f}  R@5 {actual[1]:.4f}  mAP {actual[2]:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='vv-reid-assets.zip')
    verify(parser.parse_args().archive)
