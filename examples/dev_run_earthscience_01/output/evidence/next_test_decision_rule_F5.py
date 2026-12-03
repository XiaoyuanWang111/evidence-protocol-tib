"""Executable rule for the next falsification test of one finding, written by evkit.next_test_rule
before any new data exist. decide() applies the frozen rule to the value measured on the new evidence."""

FINDING = 'F5'
FROZEN_AT = 'T+00:14:15.303849'
NEW_EVIDENCE = 'sites with collocated precipitation and slope measurements, controlling for timescale and method'
MEASURE = 'Sum of Pearson r(log10(rate), precipitation) and Pearson r(log10(rate), slope)'
UNITS = ''
OPERATOR = '>'
COMPARATOR_DESCRIPTION = ''
THRESHOLD = 0.3
RULE = 'support if observed > THRESHOLD, otherwise reject (the finding fails); revise if the measurement cannot be made'


def decide(observed):
    """Return "support", "reject" or "revise" for the value measured on the new evidence."""
    if observed is None:
        return "revise"
    if observed > THRESHOLD:
        return "support"
    return "reject"


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print(decide(float(sys.argv[1])))
    else:
        print(f"{FINDING}: {RULE}; new evidence: {NEW_EVIDENCE}; measure: {MEASURE}")
