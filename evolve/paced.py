def pick(levels, limits, state):
    """Hand-written: spread the work over many flushes instead of one long cascade."""
    newest = levels[0]
    if newest and newest[0].age == 1:  # new data was just flushed, so a new round starts
        state["spent"] = 0
        state["unit"] = max(f.size for f in newest)
    spent, unit = state.get("spent", 0), state.get("unit", 1)
    budget = 7 * unit  # how much may be rewritten per round

    if len(newest) >= limits[0]:
        cost = sum(f.size for f in newest) + max(f.overlap for f in newest)
        if spent == 0 or spent + cost <= budget:
            state["spent"] = spent + cost
            return 0, list(range(len(newest)))

    fullest, choice = 0.7, None  # start a little before a level is full
    for level in range(1, len(levels) - 1):
        files = levels[level]
        full = sum(f.size for f in files) / limits[level]
        if files and full > fullest:
            i = min(range(len(files)), key=lambda i: files[i].overlap / files[i].size)
            fullest, choice = full, (level, [i], files[i].size + files[i].overlap)
    if choice and (spent + choice[2] <= budget or fullest > 2):
        state["spent"] = spent + choice[2]
        return choice[0], choice[1]
    return None
