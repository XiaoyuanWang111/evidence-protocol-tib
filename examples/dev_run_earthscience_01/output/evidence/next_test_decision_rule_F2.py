"""Executable rule for the next falsification test of one finding, written by evkit.next_test_rule
before any new data exist. decide() applies the frozen rule to the value measured on the new evidence."""

FINDING = 'F2'
FROZEN_AT = 'T+00:10:24.178637'
NEW_EVIDENCE = 'independent glacial and fluvial field sites measured after this compilation'
MEASURE = 'mean log10(rate)_glacial minus mean log10(rate)_fluvial'
UNITS = ''
OPERATOR = '>'
COMPARATOR_DESCRIPTION = ''
THRESHOLD = 0.0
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
