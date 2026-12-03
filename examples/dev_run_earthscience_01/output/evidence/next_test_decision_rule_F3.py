"""Executable rule for the next falsification test of one finding, written by evkit.next_test_rule
before any new data exist. decide() applies the frozen rule to the value measured on the new evidence."""

FINDING = 'F3'
FROZEN_AT = 'T+00:10:25.276799'
NEW_EVIDENCE = 'independent sites measured after this compilation'
MEASURE = 'glacial Pearson r minus fluvial Pearson r of log10(rate) vs log10(time)'
UNITS = ''
OPERATOR = 'abs>'
COMPARATOR_DESCRIPTION = ''
THRESHOLD = 0.1
RULE = 'support if abs(observed) > THRESHOLD, otherwise reject (the finding fails); revise if the measurement cannot be made'


def decide(observed):
    """Return "support", "reject" or "revise" for the value measured on the new evidence."""
    if observed is None:
        return "revise"
    if abs(observed) > THRESHOLD:
        return "support"
    return "reject"


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print(decide(float(sys.argv[1])))
    else:
        print(f"{FINDING}: {RULE}; new evidence: {NEW_EVIDENCE}; measure: {MEASURE}")
