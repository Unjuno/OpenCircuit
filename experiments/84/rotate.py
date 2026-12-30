import numpy as np


def rotate(rows):
    # One prompt per table and format. Each row occupies six tokens.
    blocks = rows[..., :18].reshape(*rows.shape[:-1], 3, 6)
    out = []
    for key in range(3):
        query = blocks[..., key, :5]
        variants = []
        for pos in range(3):
            order = np.roll(blocks, pos - key, axis=-2)
            assert np.array_equal(order[..., pos, :5], query)
            variants.append(
                np.concatenate([order.reshape(*order.shape[:-2], 18), query], axis=-1)
            )
        out.append(np.stack(variants, axis=-2))
    return np.stack(out, axis=-3)
