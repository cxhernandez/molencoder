import numpy as np

from molencoder.cli.parser_download import chunk_iterator


def test_chunk_iterator_yields_all_chunks():
    dataset = np.arange(10)

    chunks = list(chunk_iterator(dataset, chunk_size=5))

    assert [chunk.tolist() for _, chunk in chunks] == [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
    ]


def test_chunk_iterator_with_small_dataset():
    dataset = np.arange(5)

    chunks = list(chunk_iterator(dataset, chunk_size=1000))

    assert len(chunks) == 1
    assert chunks[0][1].tolist() == [0, 1, 2, 3, 4]
