"""Input word of order_gen's CPU program: a linear map of the tool's reader symbols (one symbol per token)."""
WEIGHTS = {**{str(d): d + 1 for d in range(10)}, ':': 11, ',': 12, '<': 13, '>': 14, '+': 15, '~': 16, '=': 17, '=-': 18,
           '!=': 19, '!=-': 20, '?': 21, '?-': 22, '@': 23, ':?': 24, ':@': 25, 'NAME': 26, 'SP': 27, 'CS': 28, 'CE': 29,
           'OS': 30, 'OE': 31}
