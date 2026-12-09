"""Input word of turtle_gen's CPU program: a linear map of the tool's reader symbols (one symbol per token)."""
WEIGHTS = {**{str(d): d + 1 for d in range(10)}, 'TURN': 11, 'LEFT': 12, 'RIGHT': 13, 'AROUND': 14, 'FWD': 15, 'BWD': 16,
           'SP': 17, 'COMMA': 18, 'CS': 19, 'CE': 20, 'OS': 21, 'OE': 22, 'NAME': 23}
