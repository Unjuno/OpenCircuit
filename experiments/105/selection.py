def select(scores, bank):
    return [None, *bank][scores.mean(0).argmax()]
