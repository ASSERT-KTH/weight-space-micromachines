"""Input word of calc_gen's CPU program (= check_calc.W): a linear map of calc_s4's reader symbols ('+-' etc. are the merged
tokens; ' ' lights CS OS OE SP -> 25, ' $' lights CS OS SP -> 24, '$' CS -> 23)."""
WEIGHTS = {**{str(d): d + 1 for d in range(10)}, '+': 11, '-': 12, '*': 13, 'X2': 14, '/': 15, '.': 16, 'N+': 17, 'N-': 18,
           'N*': 19, 'N/': 20, 'CE': 21, 'CSN': 22, 'CS': 23, 'OS': 1, 'OE': 1, 'SP': 0}
