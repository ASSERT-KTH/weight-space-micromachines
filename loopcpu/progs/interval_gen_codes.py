"""Input word of interval_gen's CPU program: a linear map of the tool's reader symbols (one symbol per token)."""
WEIGHTS = {**{str(d): d + 1 for d in range(10)}, 'AM': 11, 'PM': 12, 'DASH': 13, 'COMMA': 14, 'SP': 15, 'CS': 16, 'CE': 17,
           'OS': 18, 'OE': 19, 'NAME': 20, 'BUSY': 21}
