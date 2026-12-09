"""Input word of track_gen's CPU program: a linear map of the tool's reader symbols (one symbol per token)."""
WEIGHTS = {**{str(d): d + 1 for d in range(10)}, ':': 11, ',': 12, '=': 13, '<': 14, '?': 15, '@': 16, ':?': 17, ':@': 18,
           'NAME': 19, 'SP': 20, 'CS': 21, 'CE': 22, 'OS': 23, 'OE': 24}
