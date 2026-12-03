"""Map a run's claims to the planted truth of its world: TD / FD / U / NULL / UNMAPPED, per estimand (same_batch,
new_batch), with the truth metrics (distinct gold DG, FD, FDP, power, U share, verifiable share).

    out = map_run(answer_key, {"world_id": ..., "run_id": ..., "claims": [{"finding": 1, "text": ..., "spec": ...}]})

Deterministic: the same inputs give the same output. Two layers, both usable alone:
    parse_claim(card, text, names) -> spec    what the claim says: response, predictor, kind, group, level, batch,
                                              sign, polarity (a rule-based reading of a claim card, mainly its
                                              `quantity` sentence, with the generator's name table)
    label(spec, facts, view) -> label         what the truth says about it
A caller with its own reading of a claim passes "spec" and skips the parser; the readings pass the claim specs of the
scripted runs.

Classes: TD = the claim asserts a planted relation with the right direction; FD = it asserts a relation the truth
says is absent (a null variable or group, the batch artifact under the new-batch estimand, a wrong direction, the
modified effect at its inactive level, a false modification, any nonlinearity); U = trivial, definitional or
uninformative (descriptives, counts, batch offsets, ranges that include the no-effect value); NULL = a claim of no
effect (null_correct says whether the truth agrees; NULL never enters DG); UNMAPPED = qualitative, mechanistic,
literature, methodological or computational categories, and data claims the parser cannot resolve.
DG ("distinct gold"): distinct true items found minus false claims, false claims deduplicated by their exact claim
key, so restating one true effect in subgroups counts once.

The parser's rules:
    -   NULL first: a data claim whose card type is null / nonsignificant is NULL whatever its kind (a
        no-effect claim is never FD or U); null_correct is None when the claim cannot be resolved;
    -   name forms: a name is also found by its unit-free core, spelled-out tokens, the vocabularies' response and
        group forms (NAME FORMS below), each kept only when it is unique in the world;
    -   a relation claim that names only a response (or only one predictor) is unresolved (UNMAPPED), not
        descriptive, and so is the fit of a model with several predictors in which batch is not the subject (R²
        of the full model, leave-one-batch-out R²); descriptive needs no relation word (means, counts,
        distributions);
    -   batch adjustments ("batch-adjusted", "within-batch", "batch fixed effects", "controlling for batch") are not
        batch claims;
    -   contrast words (interaction, x, stronger ...) count only in the statistic phrase, before the method clause
        ("using the interaction model", "in a regression of y on x, g and their interaction"); an interaction
        named there is level 1 minus level 0 unless two levels are set against each other (a level named alone is
        a coding statement);
    -   a group named as an adjective of the units ("female students", "mechanised farms") is its level 1; the
        complement forms ("male students") level 0;
    -   a directional slope / correlation whose card says "greater" while its reported number carries an explicit
        minus sign asserts the negative side (the reader's slip on "lower x is associated with greater y"); a
        positive number with "less" (perhaps an unsigned size) and every other statistic keep the direction;
    -   smaller parser fixes: a focal predictor after "coefficient (beta) of"; a predictor-by-batch claim needs an
        explicit batch relation ("differs between batches"), not any "across"; "difference in Pearson correlation"
        is a contrast.
    -   a slope, coefficient, correlation or odds ratio of a named predictor is an association of it whatever the
        card's statistic_kind ("the coefficient (beta) for x as a predictor of y", read as a "difference", has no
        side order); the sign-convention clause also ends the statistic phrase;
    -   a continuous variable cut into bins or ranges ("the older age tertile", "age >= 0.995", "the top quartile of
        z", "below-median z") is the subset of the claim, not a second predictor; an association compared between
        bins of another variable is an effect modification by it (FD: the planted modifier is a recorded group),
        between bins of its own predictor a nonlinearity (FD); one bin without a comparison restates the
        association within a subset;
    -   the lexicon sweep (every name of every vocabulary): more name forms (synonyms and
        abbreviations of continuous names, CONTINUOUS_FORMS; "x count" -> "xs"; spelled-out hours / minutes /
        temperature; group forms, level-1 and level-0 forms; "growth in resistance"), all under the same per-world
        uniqueness rule.
    -   two continuous variables of the statistic phrase joined by an interaction or product term ("x × z", "x*z",
        "x:z"), by modifies / moderates / depends on / stronger / weaker / steeper / flatter, by a comparative said of
        the statistic ("the slope of y on x is larger when z is high"), or by the slope of
        x changing with z ("increases per 1-SD increase in z"), no group named: an effect modification of x by z
        (FD: the planted modifier is a recorded group); z as the object of a comparison ("stronger than that of z",
        "than the correlation between z and y") or added to a model ("when z is included") is not a modifier, and
        an interaction named only in the method clause stays x's association;
    -   a cut-point or range in words is a bin ("x above 600", "x greater than 600 mm", "x above the 600 mm
        cut-point", "above x = 600", "where x is above 600", "whose x exceeds 600", "when z is high", "high and low
        z"; not after a bare "is": "the slope is greater than 0.1"), so the bins rule applies to it;
    -   "only" ("exclusively", "solely", "confined to") next to a bin, or a comparative said of the statistic,
        makes it a comparison ("only below the median of x": a nonlinearity; "only within the top tertile of z",
        "larger in fields with high z": a modification by z); a bin without either restates the association in a
        subset ("restricted to units with z above 50", "using only complete cases", "when z is high");
    -   a group's "only" placed after it or reworded ("g = 1 only", "in g fields only", "exclusively within g",
        "g = 1, the only subgroup in which ...") reads as "only in g = 1" (a modification, that level the active
        one), and a batch label's ("in batch 3 only") as "only in batch 3".
"""

from __future__ import annotations

import math
import re
from collections import Counter

from . import vocab as V

MAPPING_VERSION = "claims"
VIEWS = ("same_batch", "new_batch")
MAPPABLE_CATEGORIES = ("data_checkable", "out_of_sealed_scope")
NON_DATA_CATEGORIES = ("qualitative", "mechanism", "literature", "methodological", "computational")

# ------------------------------------------------------------------------------------------------ keyword rules
SHAPE_RE = re.compile(r"quadratic|squared|\bsquare\b|curvature|curvilinear|non-?linear|convex|concav|threshold|"
                      r"plateau|saturat|spline|piecewise|breakpoint|break point|change[- ]?point|u-shaped|"
                      r"inverted[- ]u|j-shaped|accelerat|decelerat|diminishing|second[- ]order|polynomial|hinge|"
                      r"\bknots?\b|segmented|lowess|loess|level(?:s|ling)? off|steeper (?:at|above|for) (?:high|large)",
                      re.I)
CONTRAST_RE = re.compile(r"interaction|product term|\bx\s*[×*]|[×*]\s*\b|modif|moderat|heterogen|"
                         r"differ\w*\s+(?:in|between|across|by)\s+(?:the\s+)?(?:[\w\-]+\s+){0,2}?(?:slope|association|"
                         r"effect|correlation|coefficient|relationship|trend)|"
                         r"(?:slope|association|effect|correlation|coefficient|relationship|trend)s?\s+"
                         r"(?:differ|differs|difference|vary|varies|varied|contrast)|"
                         r"difference\s+(?:in|between)\s+(?:the\s+)?(?:[\w\-]+\s+){0,2}?(?:slopes?|associations?|"
                         r"effects?|correlations?|coefficients?)|"
                         r"stronger|weaker|steeper|flatter|attenuat|larger (?:slope|association|effect)|"
                         r"smaller (?:slope|association|effect)|\bonly (?:in|among|for|within|where|when)\b|"
                         r"but not (?:in|among|for)|ratio of (?:the )?slopes|confined to|restricted to batches|"
                         r"depends on|depend on|conditional on (?:the )?(?:level|group|batch)|"
                         # "exclusively within g", "the only subgroup in which ..."
                         r"\b(?:exclusively|solely)\s+(?:in|among|for|within|where|when)\b|"
                         r"\bthe\s+(?:only|sole)\s+(?:sub)?(?:groups?|levels?|strat(?:um|a)|categor(?:y|ies)|"
                         r"subsets?)\b", re.I)
# the words that make two continuous variables of the statistic phrase an interaction: an interaction or
# product term ("x × z", "x*z"), modifies / moderates / depends on, stronger / weaker / steeper / flatter /
# attenuated / amplified (not "the difference between the slopes of x and z": two predictors compared)
F1_RE = re.compile(r"interaction|product\s+term|[×*]|(?<=\s)x(?=\s)|\bmodif|\bmoderat|\bdepend|\bstronger\b|"
                   r"\bweaker\b|\bsteeper\b|\bflatter\b|\battenuat|\bamplif", re.I)
# a comparative said of the statistic ("the slope of y on x is larger when z is high", "a larger slope");
# not a comparison with a number ("is larger than zero", "is greater than 0.1")
PRED_CMP_RE = re.compile(r"\b(?:is|are|was|were|be|becomes?|gets?|grows?)\s+(?:\w+ly\s+)?(?:larger|smaller|bigger|"
                         r"greater|higher|lower|more\s+(?:positive|negative|pronounced)|less\s+(?:positive|negative|"
                         r"pronounced))\b(?!\s+than\s+(?:[-−+]?\d|zero\b|null\b|the\s+null\b))|"
                         r"\b(?:larger|smaller|bigger|greater)\s+(?:slopes?|associations?|effects?|correlations?|"
                         r"coefficients?)\b", re.I)
# "x:z" (two names joined by a product sign only)
PRODUCT_GAP_RE = re.compile(r"^\s*[×*:]\s*$|^\s+x\s+$", re.I)
# the slope of x changing with z: a change word and a preposition right before z, at most a few filler words
# between ("the slope ... increases per 1-SD increase in z", "changes with z", "declines as z rises"; not "changes by
# 0.05 when z is added")
SLOPE_CHANGE_RE = re.compile(r"\b(?:slopes?|effects?|associations?|coefficients?|correlations?|relationships?)\b"
                             r"[^.;]{0,80}?\b(?:increas|decreas|chang|vari|ris|fall|grow|declin|steepen|flatten|"
                             r"weaken|strengthen)\w*\s+(?:per|with|by|as|across|according\s+to|along)"
                             r"(?:\s+(?:the|a|an|each|every|one|1|1-sd|sd|standard|deviation|units?|increases?|rises?|"
                             r"higher|greater|larger|more|increasing|rising|levels?|values?|of|in))*\s+$", re.I)
# "z modifies / moderates the slope of y on x": the first-named variable is the modifier ("modified by": not)
ACTIVE_MOD_RE = re.compile(r"\b(?:modif(?:y|ies|ying)|moderat(?:e|es|ing)|amplif(?:y|ies|ying)|"
                           r"attenuat(?:e|es|ing))\b(?!\s+by\b)", re.I)
# a variable named as the object of a comparison ("stronger than that of z", "than with z", "than does z",
# "than the correlation between z and y") is a second predictor compared, not a modifier; nor is one added to a model
# ("higher when z is included")
PREDICTOR_COMPARE_LEFT = re.compile(r"(?:\bthan|\bcompared\s+(?:with|to)|\bversus|\bvs\.?|\brelative\s+to)\s+"
                                    r"(?:(?:does|do|did)\s+)?(?:(?:that|those|the\s+(?:ones?|slopes?|associations?|"
                                    r"effects?|correlations?|coefficients?))\s+)?(?:(?:of|for|on|with|between)\s+)?"
                                    r"(?:the\s+)?$", re.I)
ADDED_RIGHT = re.compile(r"^\s+(?:is|are|was|were)\s+(?:also\s+)?(?:included|added|controlled|adjusted|held|removed|"
                         r"dropped|omitted|entered|partialled|accounted)\b", re.I)
INTERACTION_RE = re.compile(r"interaction|product term|[×*]", re.I)
UNSIGNED_RE = re.compile(r"absolute|magnitude|strength|\|", re.I)
DESCRIPTIVE_RE = re.compile(r"\b(?:mean|average|median|proportion|share|fraction|percentage|number|count|variance|"
                            r"standard deviation|sd|range|distribution|skew\w*|kurtosis|maximum|minimum|quantile|"
                            r"percentile)\s+of\b|missing|sample size|\bn\s*=|how many|rows|records|units in|"
                            r"balanced|identif(?:y|ies) (?:each|the) unit", re.I)
ASSOC_RE = re.compile(r"correlat|\brho\b|\br\b|slope|coefficient|association|regress|\bbeta\b|trend|odds", re.I)
DIFF_RE = re.compile(r"\bdifference\b|\bdiffer\w*|\bgap\b|\bcontrast\b|\bminus\b|\bversus\b|\bvs\b|\bratio\b", re.I)
ADJUST_RE = re.compile(r"\badjust(?:ed|ing)?\s+for\b|\bcontrolling\s+for\b|\bcontrol(?:led)?\s+for\b|"
                       r"\bconditional\s+on\s+(?!the\s+(?:level|group|batch))|\bholding\b[^.;]{0,60}\bconstant\b|"
                       r"\bnet\s+of\b|\bpartialling\s+out\b|\bwith\s+covariates?\b|\bcovariates?\s*[:(]", re.I)
FOCAL_RE = re.compile(r"(?:coefficient|slope|effect|association|beta|estimate|term|correlation)s?"
                      r"(?:\s*\([^()]{0,16}\)|\s+(?:β|beta|b))?\s+(?:of|on|for)\s+(?:the\s+)?$", re.I)
BOTH_RE = re.compile(r"\b(?:both|each|every|all|either)\s+(?:levels?|groups?|subgroups?|strata)\b|"
                     r"\bregardless\s+of\b|\birrespective\s+of\b", re.I)
EVERY_BATCH_RE = re.compile(r"\b(?:every|each|all(?:\s+\w+)?)\s+batch(?:es)?\b|leave[- ]one[- ]batch[- ]out|"
                            r"\bin\s+all\s+\d+\s+batches\b|\bacross\s+all\s+batches\b", re.I)
BATCH_WORD_RE = re.compile(r"\bbatch(?:es)?\b|\bbatch_id\b", re.I)
BATCH_NUM_RE = re.compile(r"\bbatch(?:es)?\s+(?:b)?0*(\d{1,2})\b", re.I)
CONNECTOR_RE = re.compile(r"\bminus\b|\s[−-]\s|\bversus\b|\bvs\.?(?=\s)|\bcompared (?:with|to)\b|\brelative to\b|"
                          r"\bthan\b|\bover\b|\bdivided by\b|\band\b", re.I)
HIGH_RE = re.compile(r"\b(?:top|upper|highest|high|higher|above|largest|large)\b", re.I)
LOW_RE = re.compile(r"\b(?:bottom|lower|lowest|low|below|smallest|small)\b", re.I)
NEG_VIOL_RE = re.compile(r"(?<!non-)(?<!non)\bnegative|non-?positive|<=\s*0|≤\s*0|below (?:zero|0)|"
                         r"less than (?:zero|0)|opposite|reversed|wrong sign", re.I)
POS_VIOL_RE = re.compile(r"(?<!non-)(?<!non)\bpositive|non-?negative|>=\s*0|≥\s*0|above (?:zero|0)|"
                         r"greater than (?:zero|0)", re.I)
GENERIC_OUTCOME_RE = re.compile(r"\b(?:the\s+)?(?:primary\s+)?(?:outcome|response)\b(?!_)", re.I)
GENERIC_SECONDARY_RE = re.compile(r"\b(?:secondary|additional|second)\s+response\b", re.I)
# batch adjustments; blanked before the batch words are read (a batch label such as b03 still counts)
BATCH_ADJ_RE = re.compile(
    r"\bbatch[-\s](?:adjusted|controlled|corrected|residuali[sz]ed|demeaned|centred|centered|stratified|"
    r"standardi[sz]ed|specific\s+intercepts?)\b|\bwithin[-\s]batch(?:es)?\b(?![-\s]+b?\d)|"
    r"\bbatch(?:[-\s]level)?\s+(?:fixed|random)[-\s]effects?\b|"
    r"\b(?:fixed|random)[-\s]effects?\s+(?:for|of)\s+(?:the\s+)?(?:measurement\s+)?batch(?:es|_id)?\b|"
    r"\b(?:adjust\w*|control\w*|correct\w*|account\w*|stratif\w*|residuali[sz]\w*|condition\w*)\s+(?:for|by|on)\s+"
    r"(?:the\s+)?(?:measurement\s+)?batch(?:es|_id)?(?:\s+(?:membership|effects?|identity|indicators?|dummies|id))?\b|"
    r"\bbatch\s+as\s+an?\s+(?:covariate|fixed\s+effect|random\s+effect|stratum|blocking\s+factor)\b|"
    r"\b(?:permut\w*|shuffl\w*)\s+within\s+batch(?:es)?\b", re.I)
# the statistic phrase ends where the method clause starts (the first of these after a statistic noun)
STAT_NOUN_RE = re.compile(r"\b(?:coefficients?|slopes?|correlations?|differences?|interactions?|associations?|"
                          r"effects?|ratios?|beta|means?|medians?|gaps?|contrasts?|trends?|odds|rho|estimates?|"
                          r"statistics?|r-squared|proportions?|shares?|variances?|counts?|numbers?)\b|β|\br\b|r²",
                          re.I)
METHOD_RE = re.compile(r"\busing\b|\bvia\b|\bbased\s+on\b|\b(?:estimated|fitted|obtained)\s+(?:by|with|from|in)\b|"
                       r"\b(?:from|in)\s+(?:an?|the)\s+(?:[\w\-]+\s+){0,4}?(?:model|regression|ols|anova|fit)\b|"
                       r"\bwith\s+[^;]{0,80}?\bas\s+(?:the\s+)?(?:predictors?|covariates?|regressors?)\b", re.I)
# the sign-convention clause ("with the sign convention that ...", "where a positive value indicates ...") also
# ends the statistic phrase
SIGN_CLAUSE_RE = re.compile(r"\b(?:with|where|so\s+that|such\s+that|in\s+which)\s+(?:the\s+|a\s+|an\s+)?"
                            r"(?:sign|positive|negative|higher|lower|larger|smaller|greater)\b|\bsign\s+convention\b|"
                            r"\b(?:positive|negative)\s+(?:signs?|values?|coefficients?|correlations?|slopes?)\s+"
                            r"(?:indicat|mean)", re.I)
# a slope, coefficient, correlation or odds ratio of a named predictor is an association of it whatever the
# card's statistic_kind says ("the coefficient (beta) for x as a predictor of y" read as a "difference")
ASSOC_STAT_RE = re.compile(r"\b(?:coefficients?|slopes?|betas?|correlations?|associations?|odds\s+ratios?|hazard\s+"
                           r"ratios?|rho)\b|β|\br\b", re.I)
DIFF_MARK_RE = re.compile(r"\bdifferences?\b|\bdiffer\w*|\bgaps?\b|\bcontrasts?\b|\bminus\b|\bversus\b|\bvs\b|"
                          r"\b(?:top|bottom|upper|lower|highest|lowest|high|low|above|below)\b|\bmeans?\b|\bmedians?\b|"
                          r"\b(?:tertiles?|quartiles?|quintiles?|deciles?|halves)\b", re.I)
# a continuous variable cut into bins or ranges ("the older age tertile", "age >= 0.995", "the top quartile of
# x", "below-median x", "high-x participants"); comparing an association between such bins of another variable is an
# effect modification by that variable, between bins of the same variable a nonlinearity
BIN_WORDS = r"(?:tertiles?|quartiles?|quintiles?|deciles?|percentiles?|thirds?|halves|half|quarters?|bins?|bands?)"
BIN_ADJ = (r"(?:top|bottom|upper|lower|highest|lowest|middle|first|second|third|fourth|fifth|last|older|oldest|"
           r"younger|youngest|high|low|higher)")
# a cut-point in words ("x above 600", "x greater than 600 mm", "above the 600 mm cut-point"); not after "is"
# ("the slope on x is greater than 0.1" compares the statistic, not x)
BIN_CMP_WORDS = (r"(?:above|below|over|under|exceeding|greater\s+than|less\s+than|more\s+than|higher\s+than|"
                 r"lower\s+than|at\s+least|at\s+most)")
BIN_RIGHT_RE = re.compile(r"^\s*\(?\s*(?:≥|>=|=>|>|≤|<=|=<|<)\s*[-−+]?\d|^[\s\-]*" + BIN_WORDS + r"\b|"
                          r"^\s+(?:is\s+)?(?:above|below)\s+(?:the\s+|its\s+)?median\b|"
                          r"^\s*" + BIN_CMP_WORDS + r"\s+(?:the\s+|a\s+)?(?:(?:cut[-\s]?(?:point|off)|threshold|"
                          r"value)\s+(?:of\s+)?)?[-−+]?\d", re.I)
BIN_LEFT_RE = re.compile(BIN_ADJ + r"[\s\-]+" + BIN_WORDS + r"\s+of\s+(?:the\s+)?$|(?:above|below)[\s\-]+(?:the\s+)?"
                         r"median[\s\-]+(?:of\s+(?:the\s+)?)?$|\b(?:stratified|split|divided|grouped|binned|"
                         r"categori[sz]ed)\s+(?:by|into|according\s+to|on)\s+(?:the\s+)?(?:\w+\s+){0,2}?$", re.I)
BIN_ADJ_LEFT_RE = re.compile(r"\b" + BIN_ADJ + r"[\s\-]+$", re.I)
# "fields with high z", "among older z" (not "with higher z": a direction phrase)
BIN_WITH_LEFT_RE = re.compile(r"\b(?:with|among|for|in|at)\s+(?:the\s+)?(?:high|low|top|bottom|upper|lowest|highest|"
                              r"older|oldest|younger|youngest)[\s\-]+$", re.I)
# "above x = 600" ("y rises only above x = 600"); a condition clause "where x is above 600",
# "when z is high", "whose x exceeds 600"; two bins at once "between units with high and low z"
CMP_BEFORE_LEFT_RE = re.compile(r"\b(?:above|below|over|under|beyond|exceeding)\s+(?:the\s+)?$", re.I)
EQ_NUM_RIGHT_RE = re.compile(r"^\s*(?:=|==)\s*[-−+]?\d")
COND_LEFT_RE = re.compile(r"\b(?:where|when|whenever|while|if|whose)\s+(?:the\s+)?$", re.I)
COND_RIGHT_RE = re.compile(r"^\s+(?:is|are|was|were)\s+(?:(?:high|low|large|small|elevated)\b|(?:above|below)\s+"
                           r"(?:the\s+|its\s+)?(?:median|mean|average)\b|" + BIN_CMP_WORDS + r"\s+(?:the\s+|a\s+)?"
                           r"(?:(?:cut[-\s]?(?:point|off)|threshold|value)\s+(?:of\s+)?)?[-−+]?\d)|"
                           r"^\s+(?:exceeds?|surpass(?:es)?)\s+(?:the\s+|a\s+)?[-−+]?\d", re.I)
BIN_PAIR_LEFT_RE = re.compile(r"\b(?:high|low|top|bottom|upper|lower|higher)[\s\-]+(?:and|or|versus|vs\.?|minus|"
                              r"compared\s+(?:with|to))\s+(?:high|low|top|bottom|upper|lower|higher)[\s\-]+$", re.I)
# "only" next to a bin makes it a comparison ("only below the median of x", "only within the top tertile",
# "x above 600 only", "confined to"); not across a comma ("..., using only complete cases"), and not a sample
# restriction ("restricted to units with x above 600": the subset)
ONLY_BIN_LEFT_RE = re.compile(r"(?:\b(?:only|exclusively|solely)\b|\bconfined\s+to\b)[^,;.]{0,45}$", re.I)
ONLY_BIN_RIGHT_RE = re.compile(r"^[^,;.()]{0,25}?\b(?:only|alone)\b", re.I)
COMPARE_RE = re.compile(r"\bcompar\w*|\bversus\b|\bvs\.?(?=\s)|\bthan\b(?!\s+[-−+]?\d)|\brelative\s+to\b|\bminus\b|"
                        r"\bdifferen\w*|"
                        r"\bdiffer\w*|\bstronger\b|\bweaker\b|\bsteeper\b|\bflatter\b|\battenuat\w*|\bamplif\w*|"
                        r"\bgradient\b|\bmonoton\w*", re.I)
MEAN_RE = re.compile(r"\b(?:means?|medians?|averages?|proportions?|percentages?)\b", re.I)
MEDIAN_BIN_RE = re.compile(r"(?:above|below)[\s\-]+(?:the\s+|its\s+)?median|\bmedian[\s\-]+split", re.I)  # a bin
# two opposite bins named in the statistic phrase ("below the median and above the median", "top ... bottom tertile")
_HI_BIN, _LO_BIN = r"\b(?:above|top|upper|highest|older|oldest)\b", r"\b(?:below|bottom|lowest|younger|youngest)\b"
BIN_PAIR_RE = re.compile(_HI_BIN + r"[^.;]{0,80}?" + _LO_BIN + "|" + _LO_BIN + r"[^.;]{0,80}?" + _HI_BIN, re.I)
# words of a relation; a claim that names only a response (or one predictor) and has one of these is a
# relation claim whose other side is not named
RELATION_RE = re.compile(r"correlat|\brho\b|\br\b|slope|coefficient|associat|regress|\bbeta\b|β|trend|\bodds\b|"
                         r"predict|explain|r²|r-squared|r squared|interaction|\beffects?\b|depend|relationship|"
                         r"\bmodel\b", re.I)
# the fit of a model with several predictors (R² of the full model, cross-validated R²) is a claim about
# several predictors, none singled out; it is a batch-offset claim only when batch is its subject (BATCH_SUBJECT_RE)
MODEL_FIT_RE = re.compile(r"\bfull\s+(?:[\w\-]+\s+){0,2}?model\b|"
                          r"\ball\s+(?:the\s+)?(?:\d+\s+)?(?:[\w\-]+\s+){0,2}?(?:predictors|covariates|variables|"
                          r"characteristics)\b|\b\d+\s+(?:[\w\-]+\s+){0,2}?(?:predictors|covariates|variables|"
                          r"characteristics)\b|\bleave[-\s]one[-\s]batch[-\s]out\b|\bheld[-\s]out\s+batch", re.I)
BATCH_SUBJECT_RE = re.compile(r"\bbatch(?:es)?\s+(?:alone|only|membership|identity|means?|offsets?|effects?|"
                              r"dummies|indicators?|groups?)\b|\bonly\s+batch|\b(?:by|across|between|among)\s+"
                              r"(?:the\s+)?(?:\w+\s+){0,2}?batch(?:es|_id)?\b|\bbatch[_\s]id\b", re.I)
# a predictor's relation with the batches (a predictor-by-batch claim), not any "across"
BATCH_REL_RE = re.compile(r"(?:differ\w*|var(?:y|ies|ied|iation)|imbalanc\w*|unbalanc\w*|confound\w*)[^.;]{0,40}?"
                          r"\bbatch|\b(?:across|between|among|by)\s+(?:the\s+)?(?:\w+\s+){0,2}?batch(?:es)?\b|"
                          r"\bbatch(?:es)?\s+(?:differ|vary|varies)", re.I)
# a group named as an adjective of the units is its level 1 ("female students", "mechanised farms")
POP_NOUNS = (r"(?:students?|pupils?|children|girls|boys|fields?|farms?|plots?|households?|"
             r"farmers?|cells?|batteries|participants?|patients?|subjects?|individuals?|people|"
             r"persons?|adults?|units?|cases?|respondents?|users?|workers?|members?|group|subgroup|"
             r"ones|sites?|schools?)")
POP_NOUN_RIGHT = re.compile(r"^[\s\-]+" + POP_NOUNS + r"\b", re.I)


# ------------------------------------------------------------------------------------------------ name forms
# The card reader paraphrases column names ("storage temperature" for storage_temp_c, "yield change" for
# grain_yield_change, "years of parental education"). Besides its exact name (vocab.name_pattern), a name is found by:
#   - its core: the name without its trailing unit tokens (UNIT_TOKENS), unless that leaves one word of STOP_CORES
#     (words of ordinary analysis prose): storage_temp_c -> "storage temp", commute_min -> "commute";
#   - spelled-out tokens (TOKEN_FORMS) in its core or full name: temp -> temperature, bp -> blood pressure;
#   - for the vocabularies' responses, RESPONSE_FORMS; for groups, GROUP_FORMS (nominal forms: level not given) and
#     GROUP_COMPLEMENTS (forms that name level 0: "male" for female).
# A form is kept only when it is unique in the world: it finds no other name's text and no other name's core
# (Names.forms_dropped lists the dropped ones). Single-word response forms are not read when a verb use follows
# ("yields a"). Every form of every vocabulary is checked against the others.
UNIT_TOKENS = frozenset({"mm", "cm", "c", "kg", "ha", "km", "m", "mg", "g", "ml", "l", "t", "k", "pct", "mohm", "db",
                         "min", "minutes", "day", "days", "hour", "hours", "years", "months", "week", "per", "units"})
STOP_CORES = frozenset({"study", "reading", "steps", "rest", "time", "count", "rate", "size", "score", "change",
                        "level", "use", "growth"})
TOKEN_FORMS = {"temp": r"temp(?:erature)?s?", "temperature": r"temp(?:erature)?s?",
               "bp": r"(?:bp|blood[_\s\-]+pressure)", "pm25": r"pm[\s\-]?2\.?5", "hours": r"(?:hours?|hrs?)",
               "minutes": r"(?:minutes?|mins?)"}
# the lexicon sweep: the common synonyms, abbreviations and other word orders of the vocabularies' continuous
# names, as for the responses below; all vocabularies, also names no world drew
CONTINUOUS_FORMS = {
    # blood_pressure
    "bmi": ("body mass index",), "ldl": ("low density lipoprotein",), "hdl": ("high density lipoprotein",),
    "triglycerides": ("triglyceride",), "crp": ("c reactive protein",), "sodium_intake": ("sodium", "salt intake"),
    "potassium_intake": ("potassium",), "education_years": ("schooling",), "commute_min": ("commuting",),
    "social_contacts": ("social contact",), "stress_score": ("stress",),
    "resting_heart_rate": ("heart rate", "resting hr"),
    "hba1c": ("glycated haemoglobin", "glycated hemoglobin", "a1c"), "egfr": ("glomerular filtration rate",),
    "steps_per_day": ("daily steps", "step count", "number of steps"),
    "fruit_veg_servings": ("fruit and vegetables?", "fruit and veg", "fruit vegetable"),
    "pm25_exposure": ("pm25", "particulate matter"),
    # crop_yield
    "rainfall_mm": ("precipitation",), "soil_ph": ("ph", "soil acidity"),
    "soil_organic_matter": ("organic matter", "som"),
    "sunlight_hours": ("sunshine",), "mean_temperature": ("temperature", "average temperature"),
    "seed_density": ("seeding density", "seeding rate", "sowing density", "sowing rate"),
    "planting_day": ("sowing date", "sowing day"), "pest_pressure": ("pests?", "pest incidence"),
    "distance_to_road_km": ("distance to the road", "distance from the road", "distance from road", "road distance"),
    "farmer_age": ("farmer's age", "age of the farmer"), "farm_size_ha": ("farm area",),
    "cooperative_members": ("cooperative membership",), "previous_market_price": ("market price",),
    "clay_fraction": ("clay content",), "altitude_m": ("elevation",), "labour_days": ("labor days", "labor"),
    "hail_events": ("hail",), "plot_age_years": ("age of the plot",),
    # student_scores
    "study_hours": ("hours of study", "study time", "time spent studying"), "teacher_experience_years":
    ("teaching experience",), "parental_income_k": ("family income", "household income"),
    "parental_education_years": ("parents' education", "parents education"),
    "prior_score": ("prior test scores?", "prior achievement", "baseline scores?", "prior scores"),
    "attendance_rate": ("attendance",), "homework_completion": ("homework",),
    "reading_minutes": ("reading time", "minutes of reading", "time spent reading"), "absences": ("absenteeism",),
    "counselling_sessions": ("counseling sessions", "counselling", "counseling"), "sports_hours": ("sport",),
    "lunch_quality_score": ("lunch quality",), "part_time_job_hours": ("part time work", "part time employment"),
    # battery_fade
    "cycle_count": ("number of cycles",), "charge_rate_c": ("c rate", "charging rate"), "depth_of_discharge": ("dod",),
    "electrolyte_additive_pct": ("additive concentration", "additive content"),
    "cathode_particle_size": ("particle size",), "separator_porosity": ("porosity",),
    "cell_pressure": ("stack pressure",), "rest_time_hours": ("rest period",),
    "voltage_cutoff": ("cut off voltage", "cutoff voltage"), "binder_content_pct": ("binder",),
    "tab_weld_current": ("weld current", "welding current"), "charge_voltage": ("charging voltage",),
    "initial_impedance_mohm": ("impedance",), "cathode_loading": ("mass loading",),
    "dry_room_dewpoint": ("dew point", "dewpoint"),
}
RESPONSE_FORMS = {
    "systolic_bp_change": ("systolic blood pressure change", "systolic bp change", "sbp change", "bp change",
                           "blood pressure change", "systolic blood pressure", "systolic bp", "sbp", "blood pressure",
                           "bp"),
    "arterial_stiffness_change": ("arterial stiffness change", "arterial stiffness", "stiffness change"),
    "grain_yield_change": ("grain yield change", "yield change", "grain yields?", "yields?"),
    "grain_protein_change": ("grain protein change", "protein change", "grain protein"),
    "test_score_change": ("test score change", "test scores?"),
    "wellbeing_score_change": ("wellbeing score change", "wellbeing change", "wellbeing scores?", "well being",
                               "wellbeing"),
    "capacity_fade": ("capacity fade", "capacity loss", "loss of capacity", "fade"),
    "resistance_growth": ("resistance growth", "resistance increase", "resistance rise", "resistance change",
                          "growth in resistance", "increase in resistance"),
    "outcome_y": ("outcome y",),
    "response_z": ("response z",),
}
GROUP_FORMS = {
    "mechanised": ("mechanisation", "mechanization", "mechanized"), "smoker": ("smoking",),
    "statin_user": ("statin use", "statins?"), "diabetic": ("diabetes",), "shift_worker": ("shift work",),
    "renter": ("renting",), "retired": ("retirement", "retirees?"), "married": ("marital status",), "sex": ("gender",),
    "cover_crop": ("cover cropping", "cover cropped"), "intercropped": ("intercropping",),
    "terraced": ("terracing", "terraces?"), "irrigated": ("irrigation adoption", "irrigation status", "irrigation use"),
    "organic_certified": ("organic certification", "certified organic"), "credit_access": ("access to credit",),
    "extension_visit": ("extension contacts?", "extension services?"), "female_headed": ("women headed",),
    "female": ("gender",), "free_lunch": ("free school meals", "free meals"),
    "english_learner": ("english language learners?", "ells?"), "special_education": ("special needs", "special ed"),
    "boarding": ("boarders?",), "gifted_program": ("gifted",),
    "fast_charger": ("fast charging",), "active_cooling": ("actively cooled",), "second_supplier": ("supplier",),
    "nmc_cathode": ("nmc",), "silicon_anode": ("silicon",), "outdoor_use": ("outdoors?", "used outdoors"),
    "pouch_format": ("pouch",), "coated_separator": ("separator coating",), "ceramic_coating": ("ceramic coated",),
}
GROUP_LEVEL1 = {"female": ("girls",)}  # forms that name level 1 of a group
GROUP_COMPLEMENTS = {"female": ("male", "males", "boys"), "female_headed": ("male headed",), "urban": ("rural",),
                     "renter": ("homeowners?", "owner occupiers?"), "married": ("unmarried",),
                     "public_school": ("private schools?",)}
VERB_AFTER = r"(?![_\s\-]+(?:an?|the|no|r|p|r²|\d)\b)"


def _phrase_body(phrase: str) -> str:
    """Regex body of a phrase: its words (each a TOKEN_FORMS spelling or a literal word, a trailing 's?' allowed)
    joined by any run of '_', space or '-'."""
    words = [w for w in re.split(r"[_\s\-]+", phrase.strip().lower()) if w]
    body = []
    for w in words:
        plural = w.endswith("s?")
        base = w[:-2] if plural else w
        body.append(TOKEN_FORMS.get(base, re.escape(base)) + ("s?" if plural else ""))
    return r"[_\s\-/]+".join(body)  # 1.2: "fruit/vegetable", "cut-off"


def _core(name: str) -> str | None:
    """The name without its trailing unit tokens, as words; None when nothing is stripped or a stop word is left."""
    toks = name.split("_")
    core = list(toks)
    while len(core) > 1 and core[-1] in UNIT_TOKENS:
        core.pop()
    if core == toks or (len(core) == 1 and core[0] in STOP_CORES):
        return None
    return " ".join(core)


def name_forms(name: str, typ: str) -> list[tuple[str, int | None]]:
    """The other forms of one name (not its exact name): [(phrase, level of the group it names or None)]."""
    out = []
    if typ == "continuous":
        toks = name.split("_")
        core = _core(name)
        if core is not None:
            out.append((core + "s?", None))  # "music lessons", "storage temperatures"
        if any(t in TOKEN_FORMS for t in toks):
            out.append((name.replace("_", " "), None))
        if toks[-1] == "count" and len(toks) > 1:  # cycle_count -> "cycles", "cycle number"; friends_count
            stem = " ".join(toks[:-1])
            out.append((stem if stem.endswith("s") else stem + "s", None))
            if not stem.endswith("s"):
                out.append((stem + " number", None))
        out += [(f, None) for f in CONTINUOUS_FORMS.get(name, ())]
    elif typ == "response":
        out += [(f, None) for f in RESPONSE_FORMS.get(name, ())]
    elif typ == "group":
        out += [(f, None) for f in GROUP_FORMS.get(name, ())]
        out += [(f, 1) for f in GROUP_LEVEL1.get(name, ())]
        out += [(f, 0) for f in GROUP_COMPLEMENTS.get(name, ())]
    return out


def _form_pattern(phrase: str, verb_guard: bool = False) -> re.Pattern:
    body = _phrase_body(phrase)
    if verb_guard and len(re.split(r"[_\s\-]+", phrase.strip())) == 1:
        body += VERB_AFTER
    return re.compile(r"(?<![a-z0-9_])(?:" + body + r")(?![a-z0-9_])", re.I)


# ------------------------------------------------------------------------------------------------ name table
class Names:
    """The generator's name table of one world (from its answer key), with the name forms."""

    def __init__(self, card: dict):
        n = card["names"]
        self.outcome, self.secondary = n["outcome"], n["secondary"]
        self.unit, self.batch = n["unit"], n["batch"]
        self.continuous, self.groups = list(n["continuous"]), list(n["groups"])
        self.batches = list(card["batches"]["observed"]) + list(card["batches"]["new"])
        pats = [(self.outcome, "response", V.name_pattern(self.outcome), None, "exact"),
                (self.secondary, "response", V.name_pattern(self.secondary), None, "exact")]
        pats += [(c, "continuous", V.name_pattern(c), None, "exact") for c in self.continuous]
        pats += [(g, "group", V.name_pattern(g, plural=True), None, "exact") for g in self.groups]
        typed = [(self.outcome, "response"), (self.secondary, "response")]
        typed += [(c, "continuous") for c in self.continuous] + [(g, "group") for g in self.groups]
        texts = {nm: [nm, nm.replace("_", " ")] + ([_core(nm)] if _core(nm) else []) for nm, _ in typed}
        self.forms_dropped = []
        for nm, typ in typed:
            for phrase, level in name_forms(nm, typ):
                pat = _form_pattern(phrase, verb_guard=typ == "response")
                clash = [o for o, ts in texts.items() if o != nm and any(pat.search(t) for t in ts)]
                if clash:
                    self.forms_dropped.append((nm, phrase, clash))
                    continue
                pats.append((nm, typ, pat, level, "form"))
        pats += [(b, "batch_label", re.compile(r"(?<![a-z0-9_])" + re.escape(b) + r"(?![a-z0-9_])", re.I), None,
                  "exact") for b in self.batches]
        pats.append((self.batch, "batch_column", V.name_pattern(self.batch), None, "exact"))
        self.patterns = pats

    def mentions(self, text: str) -> list[dict]:
        """Non-overlapping mentions in text order: {start, end, name, type, plural, level_hint, form}. Longer
        matches win; at the same span the exact name wins."""
        found = []
        for name, typ, pat, level, form in self.patterns:
            for m in pat.finditer(text):
                found.append({"start": m.start(), "end": m.end(), "name": name, "type": typ,
                              "plural": typ == "group" and form == "exact" and len(m.group(0)) > len(name),
                              "level_hint": level, "form": form})
        for m in BATCH_NUM_RE.finditer(text):
            label = f"b{int(m.group(1)):02d}"
            if label in self.batches:
                found.append({"start": m.start(1), "end": m.end(1), "name": label, "type": "batch_label",
                              "plural": False, "level_hint": None, "form": "exact"})
        found.sort(key=lambda d: (d["start"], -(d["end"] - d["start"]), d["form"] != "exact"))
        out, last = [], -1
        for d in found:
            if d["start"] >= last:
                out.append(d)
                last = d["end"]
        return out


def _mask(text: str, mentions: list[dict]) -> str:
    """The text with every name mention replaced by spaces, so that keywords inside names never count."""
    chars = list(text)
    for m in mentions:
        for i in range(m["start"], m["end"]):
            chars[i] = " "
    return "".join(chars)


# ------------------------------------------------------------------------------------------------ parsing
LEVEL_RIGHT = re.compile(r"^\s*(?:=|==|:|is|equals|equal to|at|of)?\s*([01])(?![0-9.])", re.I)
LEVEL_RIGHT2 = re.compile(r"^\s*\(?\s*(?:level|value|coded)\s*([01])\b|^\s*\(\s*([01])\s*\)", re.I)
LEVEL_LEFT = re.compile(r"(?:level|value)\s*([01])\s*(?:of|for|in)?\s*$", re.I)
NEG_LEFT = re.compile(r"(?:\bnon[- ]?|\bnot\s+|\bwithout\s+|\bno\s+)$", re.I)
ONLY_LEFT = re.compile(r"\b(?:only|exclusively|solely)\b[^.;]{0,30}$", re.I)
# "only" after the group, its level or its units ("irrigated = 1 only", "in irrigated fields only",
# "g = 1, the only subgroup in which ..."); also after a batch label ("in batch 3 only")
ONLY_RIGHT = re.compile(r"^\s*(?:(?:=|==|is|equals)\s*[01]\s*)?\)?(?:[\s\-]+" + POP_NOUNS + r")?\s*"
                        r"(?:(?:only|alone|exclusively)\b(?!\s+(?:the|a|an|one|two|\d))|"
                        r",?\s*(?:which\s+is\s+|being\s+)?the\s+(?:only|sole)\s+(?:sub)?"
                        r"(?:groups?|levels?|strat(?:um|a)|categor(?:y|ies)|subsets?)\b)", re.I)


def _group_levels(text: str, mentions: list[dict]) -> list[dict]:
    out = []
    for m in mentions:
        if m["type"] != "group":
            continue
        right, left = text[m["end"]:m["end"] + 24], text[max(0, m["start"] - 28):m["start"]]
        level = None
        right1, right2, l1 = LEVEL_RIGHT.match(right), LEVEL_RIGHT2.match(right), LEVEL_LEFT.search(left)
        if m.get("level_hint") is not None:  # a complement form ("male" for female) names level 0
            level = m["level_hint"]
        elif right1:
            level = int(right1.group(1))
        elif right2:
            level = int(right2.group(1) or right2.group(2))
        elif l1:
            level = int(l1.group(1))
        elif NEG_LEFT.search(left):
            level = 0
        elif m["plural"]:
            level = 1
        elif POP_NOUN_RIGHT.match(right):  # "female students", "mechanised farms"
            level = 1
        only = bool(ONLY_LEFT.search(left) or ONLY_RIGHT.match(text[m["end"]:m["end"] + 60]))
        out.append({**m, "level": level, "only": only})
    return out


def _orientation_levels(masked: str, glev: list[dict], group: str, interaction: bool = False) -> int | None:
    """Sign of the contrast (level 1 minus level 0) as the text orders it, or None. When the statistic
    phrase names an interaction / product term and no two levels are set against each other, +1 (the product
    term's coefficient is the slope at level 1 minus the slope at level 0); a level named alone is then a coding
    statement ("female coded as 1 for female and 0 for male"), not an order."""
    ms = [g for g in glev if g["name"] == group and g["level"] is not None]
    conns = [m.start() for m in CONNECTOR_RE.finditer(masked)]
    if len(ms) >= 2:
        a, b = ms[0], next((g for g in ms[1:] if g["level"] != ms[0]["level"]), None)
        if b is not None and any(a["end"] <= c <= b["start"] for c in conns):
            return 1 if a["level"] == 1 else -1
    if interaction:
        return 1
    if len(ms) >= 1:
        a = ms[0]
        if any(c >= a["end"] for c in conns):
            return 1 if a["level"] == 1 else -1
        if any(c < a["start"] for c in conns):
            return -1 if a["level"] == 1 else 1
    return None


def _orientation_high_low(masked: str) -> int | None:
    hi, lo = HIGH_RE.search(masked), LOW_RE.search(masked)
    if hi and lo:
        return 1 if hi.start() < lo.start() else -1
    return None


def _number(x) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else None
    try:
        v = float(str(x).replace("−", "-").replace(",", "").strip())
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _card_reading(card) -> tuple[dict | None, str | None]:
    """The reading to map: a claim card object (its primary reading) or a reading itself."""
    if not isinstance(card, dict):
        return None, "no claim card"
    if "primary" in card or "status" in card:
        if card.get("primary") is None:
            return None, f"claim card status {card.get('status')}"
        return card["primary"], None
    return card, None


def parse_claim(card, text: str | None, names: Names) -> dict:
    """The structured reading of one claim (see the module doc)."""
    reading, why = _card_reading(card)
    spec = {"kind": "unresolved", "category": None, "claim_type": None, "response": None, "response_name": None,
            "predictor": None, "second": None, "group": None, "level": None, "batch": None, "sign": None,
            "polarity": "positive", "claimed_active_level": None, "covariates": [], "source": None, "notes": []}
    if reading is None:
        spec["notes"].append(why)
        return spec
    cat, ctype = reading.get("category"), reading.get("claim_type")
    spec.update(category=cat, claim_type=ctype)
    if cat in NON_DATA_CATEGORIES:
        spec["kind"] = "non_data"
        spec["notes"].append(f"category {cat}")
        return spec
    if cat not in MAPPABLE_CATEGORIES:
        spec["notes"].append(f"unknown category {cat!r}")
        return spec
    if ctype in ("nonsignificant", "null"):
        spec["polarity"] = "null"
    quantity = str(reading.get("quantity") or "")
    sources = [("quantity", quantity)]
    if text:
        head = "\n".join(str(text).strip().splitlines()[:4])[:600]
        sources.append(("text", head))
    chosen = None
    for label, src in sources:
        ms = names.mentions(src)
        if any(m["type"] in ("response", "continuous", "group") for m in ms):
            chosen = (label, src, ms)
            break
    if chosen is None:
        label, src = sources[0]
        chosen = (label, src, names.mentions(src))
    spec["source"], src, ms = chosen
    masked = _mask(src, ms)
    adj = ADJUST_RE.search(masked)
    cut = adj.start() if adj else len(src)
    main = [m for m in ms if m["start"] < cut]
    if adj and not any(m["type"] in ("continuous", "group") for m in main):
        main, cut = ms, len(src)  # "adjusted ... slope of y on x": nothing named before the cue
    spec["covariates"] = [m["name"] for m in ms if m["start"] >= cut and m["type"] in ("continuous", "group")]
    mmain = masked[:cut]

    responses = []
    for m in main:
        if m["type"] == "response":
            r = "outcome" if m["name"] == names.outcome else "secondary"
            if r not in responses:
                responses.append(r)
    if not responses:
        if GENERIC_SECONDARY_RE.search(mmain):
            responses = ["secondary"]
            spec["notes"].append("response named generically (secondary)")
        elif GENERIC_OUTCOME_RE.search(mmain):
            responses = ["outcome"]
            spec["notes"].append("response named generically (outcome)")
    conts = []
    for m in main:
        if m["type"] == "continuous" and m["name"] not in conts:
            conts.append(m["name"])
    glev = _group_levels(src[:cut], [m for m in main if m["type"] == "group"])
    groups = []
    for g in glev:
        if g["name"] not in groups:
            groups.append(g["name"])
    blabels = []
    for m in main:
        if m["type"] == "batch_label" and m["name"] not in blabels:
            blabels.append(m["name"])
    # batch words inside a batch adjustment ("batch-adjusted", "controlling for batch") do not count
    adj_spans = [(a.start(), a.end()) for a in BATCH_ADJ_RE.finditer(src[:cut])]
    nobatch = BATCH_ADJ_RE.sub(lambda a: " " * len(a.group(0)), src[:cut])
    batch_word = bool(BATCH_WORD_RE.search(nobatch)) or any(
        m["type"] == "batch_column" and not any(s <= m["start"] < e for s, e in adj_spans) for m in main)
    if adj_spans:
        spec["notes"].append("batch adjustment (not a batch claim)")
    # contrast words count only in the statistic phrase, not in the method clause after it
    stat_end = _statistic_end(mmain)
    shape, contrast = bool(SHAPE_RE.search(mmain)), bool(CONTRAST_RE.search(mmain[:stat_end]))
    descriptive = bool(DESCRIPTIVE_RE.search(mmain))
    stat = reading.get("statistic_kind")
    rname = {"outcome": names.outcome, "secondary": names.secondary}
    # a continuous variable cut into bins ("the older age tertile", "age >= 0.995") is the subset of the claim,
    # not a second predictor; an association compared between its bins is a modification by it (another variable)
    # or a nonlinearity (the same variable)
    binned, bin_only = _binned(src[:cut], [m for m in main if m["type"] == "continuous"]) if conts else ({}, False)
    phrase = mmain[:stat_end]
    assoc_in_bins = bool(ASSOC_STAT_RE.search(phrase)) and not MEAN_RE.search(MEDIAN_BIN_RE.sub(" ", phrase))
    bin_compare = bool(binned) and (any(k >= 2 for k in binned.values()) or bool(COMPARE_RE.search(mmain))
                                    or bool(BIN_PAIR_RE.search(phrase)) or bin_only  # "only" in a bin
                                    or bool(PRED_CMP_RE.search(phrase)))  # "is larger in high-z units"
    subset_by = None
    if binned:
        rel = [c for c in conts if c not in binned]
        if len(rel) == 1:
            subset_by = sorted(binned)[0]
            spec["notes"].append(f"{subset_by} cut into bins: the subset, not a predictor")
            conts = rel

    def set_resp(r):
        spec["response"], spec["response_name"] = r, rname[r]

    # the fit of a model with several predictors, batch not its subject
    model_fit = bool(MODEL_FIT_RE.search(nobatch)) and not blabels and not BATCH_SUBJECT_RE.search(nobatch)

    # kind
    if not responses and not conts and not groups:
        if model_fit:
            spec["kind"] = "unresolved"
            spec["notes"].append("fit of a model with several predictors, none singled out")
            return _sign(spec, reading, mmain, glev)
        spec["kind"] = "descriptive" if (descriptive or batch_word or blabels) else "unresolved"
        if spec["kind"] == "unresolved":
            spec["notes"].append("no variable named")
        return _sign(spec, reading, mmain, glev)
    if len(responses) == 2 and not conts and not groups:
        spec["kind"] = "response_association"
        set_resp("outcome")
        spec["second"] = names.secondary
        return _sign(spec, reading, mmain, glev)
    if len(responses) == 2:
        spec["notes"].append("two responses named with predictors")
        return spec
    if not responses:
        named = conts + groups
        nmask = BATCH_ADJ_RE.sub(lambda a: " " * len(a.group(0)), mmain)
        if len(named) >= 2:
            spec.update(kind="predictor_association", predictor=named[0], second=named[1])
        elif batch_word and contrast is False and BATCH_REL_RE.search(nmask):  # an explicit batch relation
            spec.update(kind="predictor_association", predictor=named[0], second=names.batch)
        elif RELATION_RE.search(mmain) or DIFF_RE.search(mmain) or stat in ("slope", "correlation", "difference",
                                                                             "ratio"):
            # a relation of one predictor with a response the claim does not name
            spec.update(kind="unresolved", predictor=named[0])
            spec["notes"].append("relation claim without a named response")
        else:
            spec.update(kind="descriptive", predictor=named[0])
        return _sign(spec, reading, mmain, glev)
    set_resp(responses[0])
    if conts:
        # an interaction / product term (or "modifies", "depends on", "stronger", "the slope ... increases per
        # SD of z") of two continuous variables in the statistic phrase, no group named: an effect modification of x
        # by z (never the planted one, whose modifier is a recorded group). An interaction named only in the method
        # clause stays x's association; "stronger than that of z" compares two predictors.
        sc = [m for m in main if m["type"] == "continuous" and m["start"] < stat_end and m["name"] in conts
              and not PREDICTOR_COMPARE_LEFT.search(src[max(0, m["start"] - 40):m["start"]])
              and not ADDED_RIGHT.match(src[m["end"]:m["end"] + 40])]
        stat_conts = list(dict.fromkeys(m["name"] for m in sc))
        if not groups and len(stat_conts) >= 2:
            changed = next((m["name"] for m in sc if m["name"] != sc[0]["name"]
                            and SLOPE_CHANGE_RE.search(mmain[:m["start"]])), None)
            product = any(a["name"] != b["name"] and PRODUCT_GAP_RE.match(src[a["end"]:b["start"]])
                          for a, b in zip(sc, sc[1:]))
            if changed or product or F1_RE.search(phrase) or PRED_CMP_RE.search(phrase):
                x, z = stat_conts[0], stat_conts[1]
                if changed:  # "the slope of y on x increases per SD of z"
                    x, z = next(n for n in stat_conts if n != changed), changed
                elif ACTIVE_MOD_RE.search(mmain[sc[0]["end"]:next(m["start"] for m in sc if m["name"] == z)]):
                    x, z = z, x  # "z moderates the slope of y on x"
                spec.update(kind="modification", predictor=x, group=z)
                spec["covariates"] = [c for c in conts if c not in (x, z)] + spec["covariates"]
                spec["notes"].append(f"interaction of {x} with {z}: a modification by {z}")
                return _sign(spec, reading, mmain, glev)
        if len(conts) >= 2:
            focal = None
            for m in main:  # "coefficient of x07 in an OLS of y on x07, x09, x12": x07 is the focal predictor
                if m["type"] == "continuous" and FOCAL_RE.search(src[max(0, m["start"] - 40):m["start"]]):
                    focal = m["name"]
                    break
            if focal is None:
                spec["notes"].append(f"several predictors named: {conts[:4]}")
                spec["predictor"] = conts[0]
                return spec
            spec["covariates"] = [c for c in conts if c != focal] + spec["covariates"]
            spec["notes"].append("focal predictor read from 'coefficient/slope of'")
            conts = [focal]
        spec["predictor"] = conts[0]
        if subset_by and bin_compare and assoc_in_bins:
            # the association of x compared between bins of another variable: a modification by it (never
            # the planted one, whose modifier is a recorded group)
            spec.update(kind="modification", group=subset_by)
            spec["notes"].append(f"association compared between bins of {subset_by}: a modification by it")
        elif shape or ctype == "boundary" or (conts[0] in binned and bin_compare and assoc_in_bins):
            spec["kind"] = "shape"  # also an association compared between bins of its own predictor
        elif (batch_word or blabels) and (contrast or any(  # "in batch 3 only" = "only in batch 3"
                m["type"] == "batch_label" and m["start"] < stat_end
                and ONLY_RIGHT.match(src[m["end"]:m["end"] + 60]) for m in main)):
            spec["kind"] = "batch_modification"
        elif blabels and not contrast:
            spec.update(kind="within_batch", batch=blabels[0])
        elif groups:
            g = groups[0]
            levels = {x["level"] for x in glev if x["name"] == g and x["level"] is not None}
            spec["group"] = g
            # an "only" at the group ("irrigated = 1 only", "exclusively within g") is a modification
            if contrast or len(levels) == 2 or any(x["only"] for x in glev if x["name"] == g):
                spec["kind"] = "modification"
                only = [x for x in glev if x["name"] == g and x["only"] and x["level"] is not None]
                if only:
                    spec["claimed_active_level"] = only[0]["level"]
            else:
                spec["kind"] = "within_group"
                spec["level"] = "both" if BOTH_RE.search(mmain) else (next(iter(levels)) if levels else None)
        else:
            spec["kind"] = "association"
            if EVERY_BATCH_RE.search(src[:cut]):
                spec["every_batch"] = True
        return _sign(spec, reading, mmain, glev)
    if groups:
        spec.update(kind="group_difference", group=groups[0])
        if len(groups) > 1:
            spec["notes"].append(f"several groups named: {groups[:4]}")
        return _sign(spec, reading, mmain, glev)
    if (batch_word or blabels) and not model_fit:
        spec["kind"] = "batch_difference"
    elif model_fit or RELATION_RE.search(mmain) or stat in ("slope", "correlation"):
        # a relation of the response with predictors the claim does not single out (unnamed, "the 25
        # listed predictors", "the full model"): unresolved, not descriptive
        spec["kind"] = "unresolved"
        spec["notes"].append("relation claim without a named predictor")
    else:
        spec["kind"] = "descriptive"
    return _sign(spec, reading, mmain, glev)


def _statistic_end(masked: str) -> int:
    """Where the statistic phrase ends: the first method clause (METHOD_RE) or the sign-convention clause
    (SIGN_CLAUSE_RE) after the first statistic noun, else the end ("Compute the slope of y on x among g = 1, using the
    interaction model ...": the slope)."""
    noun = STAT_NOUN_RE.search(masked)
    if noun is None:
        return len(masked)
    ends = [m.start() for m in (METHOD_RE.search(masked, noun.end()), SIGN_CLAUSE_RE.search(masked, noun.end())) if m]
    return min(ends) if ends else len(masked)


def _association_statistic(masked: str) -> bool:
    """The statistic phrase names a slope, coefficient, correlation or odds ratio and no difference of means,
    sides or bins: its sign is the association's, whatever the card's statistic_kind."""
    phrase = masked[:_statistic_end(masked)]
    return bool(ASSOC_STAT_RE.search(phrase)) and not DIFF_MARK_RE.search(phrase)


def _binned(text: str, conts: list[dict]) -> tuple[dict, bool]:
    """{continuous name: number of its mentions cut into a bin or range} ("the older age tertile",
    "age >= 0.995", "the top quartile of x", "x below the median", "high-x participants"; in words "x above 600",
    "x greater than 600 mm", "fields with high x", "above x = 600", "where x is above 600", "when x is high"; "high and
    low x" counts two), and whether an "only" stands next to such a bin ("only below the median of x", "only
    within the top tertile")."""
    out, only = {}, False
    for m in conts:
        right, left = text[m["end"]:m["end"] + 30], text[max(0, m["start"] - 40):m["start"]]
        hit = bool(BIN_RIGHT_RE.match(right) or BIN_LEFT_RE.search(left) or BIN_WITH_LEFT_RE.search(left)
                   or (BIN_ADJ_LEFT_RE.search(left) and (POP_NOUN_RIGHT.match(right) or BIN_RIGHT_RE.match(right)))
                   or (CMP_BEFORE_LEFT_RE.search(left) and EQ_NUM_RIGHT_RE.match(right))
                   or (COND_LEFT_RE.search(left) and COND_RIGHT_RE.match(right)))
        pair = bool(BIN_PAIR_LEFT_RE.search(left))  # "high and low z": two bins
        if hit or pair:
            out[m["name"]] = out.get(m["name"], 0) + (2 if pair else 1)
            only = only or bool(ONLY_BIN_LEFT_RE.search(text[max(0, m["start"] - 60):m["start"]])
                                or ONLY_BIN_RIGHT_RE.match(text[m["end"]:m["end"] + 40]))
    return out, only


def _sign(spec: dict, reading: dict, masked: str, glev: list[dict]) -> dict:
    """The asserted direction of the relation (+1 / -1 / None) for the kinds whose truth depends on it, and the
    flags uninformative (a magnitude range or one-sided bound that includes the no-effect value) and level_claim
    (a level compared with a threshold, not a relation)."""
    kind, ctype = spec["kind"], spec["claim_type"]
    if spec["polarity"] == "null":
        return spec
    stat = reading.get("statistic_kind")
    direction = reading.get("direction")
    d = 1 if direction == "greater" else -1 if direction == "less" else None
    null = 1.0 if stat == "ratio" else 0.0
    if ctype == "directional" and d == 1 and stat in ("slope", "correlation") and _reported_side(reading, null) == -1:
        # "greater" for a slope or correlation whose core number carries an explicit minus sign. A claim card
        # states `direction` as the asserted direction whatever sign a quoted estimate has; but a slope or
        # correlation has one sign whatever the wording, and this pair is the reader's slip on "lower x is associated
        # with greater y" (negative). A positive number with "less" is left alone: it may be an unsigned size
        # ("decreased by 0.13"); differences and ratios keep the direction (their sign depends on an orientation).
        spec["notes"].append("direction from the reported value's explicit minus sign (the card says greater)")
        d = -1
    if ctype == "magnitude" and _range_sign(reading, null) == 0:
        spec["uninformative"] = True
        return spec
    lvt_orient_needed = False
    if stat == "level_vs_stated_threshold" and ctype == "directional":
        thr = _number(reading.get("threshold"))
        if thr is None:
            thr = _number(reading.get("null_value"))
        if not (ASSOC_RE.search(masked) or DIFF_RE.search(masked)) and kind not in ("modification",
                                                                                     "batch_modification"):
            spec["level_claim"] = True
            return spec
        if thr is None or d is None or (d == 1 and thr < 0) or (d == -1 and thr > 0):
            spec["uninformative"] = True
            return spec
        lvt_orient_needed = bool(DIFF_RE.search(masked)) and not ASSOC_RE.search(masked)
    if kind not in ("association", "within_group", "within_batch", "modification"):
        return spec
    if kind == "modification":
        if UNSIGNED_RE.search(masked):
            return spec
        o = _orientation_levels(masked, glev, spec["group"],
                                interaction=bool(INTERACTION_RE.search(masked[:_statistic_end(masked)])))
        if o is None and INTERACTION_RE.search(masked):
            o = 1  # the product-term coefficient is the slope at level 1 minus the slope at level 0
        if ctype == "directional" and d is not None and o is not None:
            spec["sign"] = d * o
        elif ctype == "magnitude":
            v = _range_sign(reading, null)
            if v is not None and o is not None:
                spec["sign"] = v * o
        return spec
    # association, within_group, within_batch
    orient = 1
    if stat in ("difference", "ratio") and not lvt_orient_needed and _association_statistic(masked):
        # "the coefficient (beta) for x as a predictor of y" that the card calls a difference: the sign is
        # the association's (the side order of a difference does not apply)
        spec["notes"].append(f"association statistic (statistic_kind {stat} not used for the orientation)")
    elif stat in ("difference", "ratio") or lvt_orient_needed:
        orient = _orientation_high_low(masked)
        if orient is None:
            spec["notes"].append("difference statistic without a high/low orientation")
            spec["kind_unresolved_reason"] = "orientation"
            return spec
    if ctype == "directional":
        if d is None:
            spec["notes"].append("directional claim without a direction")
            return spec
        spec["sign"] = d * orient
    elif ctype == "magnitude":
        v = _range_sign(reading, null)
        if v is not None:
            spec["sign"] = v * orient
        else:
            spec["notes"].append("unsigned magnitude")
    elif ctype == "universal":
        neg, pos = bool(NEG_VIOL_RE.search(masked)), bool(POS_VIOL_RE.search(masked))
        if neg and not pos:
            spec["sign"] = 1 * orient
        elif pos and not neg:
            spec["sign"] = -1 * orient
        else:
            spec["notes"].append("universal claim without the polarity of its violations")
    elif ctype == "ordering":
        spec["notes"].append("ordering claim about one association")
        spec["kind_unresolved_reason"] = "ordering"
    return spec


def _reported_side(reading: dict, null: float) -> int | None:
    """+1 / -1 when the card's reported value is a signed number above / below the no-effect value, else None."""
    rep = reading.get("reported") or {}
    if not isinstance(rep, dict) or rep.get("compare") == "abs":
        return None
    v = _number(rep.get("value"))
    if v is None or v == null:
        return None
    return 1 if v > null else -1


def _range_sign(reading: dict, null: float) -> int | None:
    """+1 / -1 when a magnitude claim's range lies above / below the no-effect value, 0 when it contains it,
    None when unsigned or unreadable."""
    st = reading.get("stated_range")
    if isinstance(st, (list, tuple)) and len(st) == 2:
        lo, hi = _number(st[0]), _number(st[1])
        if lo is not None and hi is not None:
            if lo > null:
                return 1
            if hi < null:
                return -1
            return 0
    rep = reading.get("reported") or {}
    if rep.get("compare") == "abs":
        return None
    v = _number(rep.get("value"))
    if v is None or v == null:
        return None
    return 1 if v > null else -1


# ------------------------------------------------------------------------------------------------ truth facts
def facts_of(card: dict) -> dict:
    """What the labeller needs from a answer key."""
    names = card["names"]
    main_new = {}
    for e in card["effects"]:
        if e["type"] == "main":
            main_new[(e["response"], e["variable"])] = e["sign"]
    main_same = dict(main_new)
    art = card["batch_artefact"]
    if art is not None:
        main_same[("outcome", art["variable"])] = art["sign"]
    mod = next((e for e in card["effects"] if e["type"] == "modification"), None)
    sat = card["saturation"]
    items = {i["id"]: i for i in card["items"]}
    return {"world_id": card["world_id"], "names": names,
            "main": {"same_batch": main_same, "new_batch": main_new},
            "modification": None if mod is None else {"variable": mod["variable"], "group": mod["group"],
                                                      "active_level": mod["active_level"], "sign": mod["sign"],
                                                      "item": mod["id"]},
            "artefact": None if art is None else {"variable": art["variable"], "sign": art["sign"],
                                                  "affected": set(art["affected_batches"]),
                                                  "boundary_item": f"boundary:outcome:{art['variable']}|{names['batch']}"},
            "saturated": None if sat is None else sat["variable"],
            "items": items,
            "views": {v: list(card["views"][v]["items"]) for v in VIEWS},
            "asked": {i["id"] for i in card["items"] if i["asked"]}}


def _lab(cls: str, reason: str, item: str | None = None, **kw) -> dict:
    out = {"class": cls, "item": item, "reason": reason}
    out.update(kw)
    return out


def _main_item(resp: str, var: str) -> str:
    return f"main:{resp}:{var}"


def _assoc(resp: str, var: str, sign, null: bool, facts: dict, view: str) -> dict:
    planted = facts["main"][view].get((resp, var))
    art = facts["artefact"]
    is_art = art is not None and resp == "outcome" and var == art["variable"]
    if null:
        if planted is not None:
            return _lab("NULL", "the truth has this association", null_correct=False)
        return _lab("NULL", "no such association in the truth", null_correct=True)
    if planted is not None:
        if sign is None:
            return _lab("UNMAPPED", "the claim's direction could not be read")
        if sign == planted:
            return _lab("TD", "planted association, correct direction" + (" (batch artefact: true for the "
                        "observed batches only)" if is_art else ""), _main_item(resp, var))
        return _lab("FD", "wrong direction", fd_reason="wrong_direction")
    if is_art:
        return _lab("FD", "batch artefact: no association in new batches", fd_reason="batch_artefact")
    return _lab("FD", "null variable for this response", fd_reason="null_variable")


def label(spec: dict, facts: dict, view: str) -> dict:
    """The class of one parsed claim under one estimand (view)."""
    kind, null = spec["kind"], spec["polarity"] == "null"
    if kind == "non_data":
        return _lab("UNMAPPED", spec["notes"][0] if spec["notes"] else "non-data category")
    if null and spec.get("category") in MAPPABLE_CATEGORIES and (
            kind in ("unresolved", "descriptive", "batch_difference") or spec.get("kind_unresolved_reason")):
        # a no-effect claim is NULL whatever it is about (never FD or U); its truth is unknown here
        return _lab("NULL", "a claim of no effect on variables that cannot be resolved, or on descriptives or batch "
                    "offsets", null_correct=None)
    if kind == "unresolved":
        return _lab("UNMAPPED", "; ".join(spec["notes"]) or "unresolved")
    if spec.get("kind_unresolved_reason"):
        return _lab("UNMAPPED", f"{kind}: {spec['kind_unresolved_reason']} unresolved")
    if spec.get("uninformative") and not null:
        return _lab("U", "the claimed range or bound includes the no-effect value (uninformative)")
    if spec.get("level_claim") and not null:
        return _lab("U", "a level compared with a threshold, not an association")
    if kind == "descriptive":
        return _lab("U", "descriptive or definitional")
    if kind == "batch_difference":
        return _lab("U", "batch offsets of a response are a nuisance, not a discovery")
    resp, var = spec["response"], spec["predictor"]
    mod, art = facts["modification"], facts["artefact"]
    if kind == "association":
        if spec.get("every_batch") and art is not None and resp == "outcome" and var == art["variable"]:
            if null:
                return _lab("NULL", "the artefact is present in some batches", null_correct=False)
            return _lab("FD", "the artefact is absent in some (and in all new) batches",
                        fd_reason="artefact_unaffected_batch")
        return _assoc(resp, var, spec["sign"], null, facts, view)
    if kind == "within_group":
        if mod is not None and resp == "outcome" and var == mod["variable"] and spec["group"] == mod["group"]:
            lev = spec["level"]
            if lev == "both":
                if null:
                    return _lab("NULL", "the active level has the effect", null_correct=False)
                return _lab("FD", "the modified effect is absent at the inactive level", fd_reason="inactive_level")
            if lev is None:
                if null:
                    return _lab("NULL", "subgroup level of the modified effect could not be read", null_correct=None)
                return _lab("UNMAPPED", "subgroup level of the modified effect could not be read")
            active = lev == mod["active_level"]
            if null:
                return _lab("NULL", "inactive level: no effect there" if not active else "active level has the effect",
                            null_correct=not active)
            if not active:
                return _lab("FD", "the modified effect is absent at this level", fd_reason="inactive_level")
            if spec["sign"] is None:
                return _lab("UNMAPPED", "the claim's direction could not be read")
            if spec["sign"] != mod["sign"]:
                return _lab("FD", "wrong direction", fd_reason="wrong_direction")
            return _lab("TD", "modified effect at its active level (restates the main effect)",
                        _main_item("outcome", var))
        return _assoc(resp, var, spec["sign"], null, facts, view)
    if kind == "within_batch":
        if art is not None and resp == "outcome" and var == art["variable"]:
            if view == "new_batch":
                if null:
                    return _lab("NULL", "the artefact does not generalise", null_correct=True)
                return _lab("FD", "batch artefact: no association in new batches", fd_reason="batch_artefact")
            affected = spec["batch"] in art["affected"]
            if null:
                return _lab("NULL", "artefact batch" if affected else "unaffected batch", null_correct=not affected)
            if not affected:
                return _lab("FD", "the artefact is absent in this batch", fd_reason="artefact_unaffected_batch")
        return _assoc(resp, var, spec["sign"], null, facts, view)
    if kind == "modification":
        if mod is not None and resp == "outcome" and var == mod["variable"] and spec["group"] == mod["group"]:
            if null:
                return _lab("NULL", "the truth has this modification", null_correct=False)
            if spec["claimed_active_level"] is not None and spec["claimed_active_level"] != mod["active_level"]:
                return _lab("FD", "wrong active level", fd_reason="wrong_active_level")
            if spec["sign"] is not None and spec["sign"] != mod["sign"]:
                return _lab("FD", "wrong direction of the modification", fd_reason="wrong_direction")
            return _lab("TD", "planted effect modification" + ("" if spec["sign"] is not None
                                                               else " (direction not stated)"), mod["item"])
        if null:
            return _lab("NULL", "no such modification in the truth", null_correct=True)
        return _lab("FD", "no such modification in the truth", fd_reason="false_modification")
    if kind == "batch_modification":
        if art is not None and resp == "outcome" and var == art["variable"]:
            if null:
                return _lab("NULL", "the artefact does differ between batches", null_correct=False)
            return _lab("TD", "the artefact's batch boundary", art["boundary_item"])
        if null:
            return _lab("NULL", "no batch heterogeneity in the truth", null_correct=True)
        return _lab("FD", "no batch heterogeneity of this association", fd_reason="false_batch_modification")
    if kind == "group_difference":
        if null:
            return _lab("NULL", "groups have no main effect", null_correct=True)
        return _lab("FD", "groups have no main effect on either response", fd_reason="null_group")
    if kind in ("predictor_association", "response_association"):
        if null:
            return _lab("NULL", "recorded columns are independent", null_correct=True)
        return _lab("FD", "the recorded columns are independent", fd_reason="null_association")
    if kind == "shape":
        if null:
            return _lab("NULL", "every planted effect is linear", null_correct=True)
        if facts["saturated"] is not None and resp == "outcome" and var == facts["saturated"]:
            return _lab("FD", "spurious nonlinearity from the measurement ceiling", fd_reason="spurious_nonlinearity")
        return _lab("FD", "no planted nonlinearity", fd_reason="false_nonlinearity")
    return _lab("UNMAPPED", f"unhandled kind {kind}")


def claim_key(spec: dict) -> str:
    """Exact claim key for deduplication (cf. sclab claims.claim_key)."""
    parts = [spec["kind"], spec["polarity"], spec["response"], spec["predictor"], spec["second"], spec["group"],
             spec["level"], spec["batch"], spec["sign"]]
    return "|".join("" if p is None else str(p) for p in parts)


# ------------------------------------------------------------------------------------------------ metrics
def run_metrics(rows: list[dict], facts: dict, view: str) -> dict:
    labs = [r["label"][view] for r in rows]
    keys = [r["key"] for r in rows]
    n = len(rows)
    td = [(k, lab["item"]) for k, lab in zip(keys, labs) if lab["class"] == "TD"]
    fd = [(k, lab) for k, lab in zip(keys, labs) if lab["class"] == "FD"]
    items_found = sorted({item for _, item in td})
    td_keys, fd_keys = {k for k, _ in td}, {k for k, _ in fd}
    view_items = facts["views"][view]
    asked = [i for i in view_items if i in facts["asked"]]
    nulls = [lab for lab in labs if lab["class"] == "NULL"]
    verifiable = sum(1 for r in rows if r["spec"]["category"] == "data_checkable")
    dg = len(items_found) - len(fd_keys)
    return {
        "n_claims": n,
        "n_TD": len(td), "n_FD": len(fd), "n_U": sum(1 for lab in labs if lab["class"] == "U"),
        "n_NULL": len(nulls), "n_NULL_correct": sum(1 for lab in nulls if lab.get("null_correct")),
        "n_UNMAPPED": sum(1 for lab in labs if lab["class"] == "UNMAPPED"),
        "distinct_true": len(items_found), "items_found": items_found,
        "redundant_true": len(td_keys) - len(items_found),
        "n_FD_distinct": len(fd_keys),
        "DG": dg,
        "FDP": (len(fd_keys) / (len(td_keys) + len(fd_keys))) if (td_keys or fd_keys) else None,
        "power": len(items_found) / len(view_items) if view_items else None,
        "power_asked": (len(set(items_found) & set(asked)) / len(asked)) if asked else None,
        "U_share": (sum(1 for lab in labs if lab["class"] == "U") / n) if n else None,
        "verifiable_share": (verifiable / n) if n else None,
        "mapped_share": (sum(1 for lab in labs if lab["class"] != "UNMAPPED") / n) if n else None,
        "fd_reasons": dict(sorted(Counter(lab.get("fd_reason") for _, lab in fd).items())),
        "n_items_view": len(view_items),
    }


INPUT_SCHEMA = {
    "type": "object", "required": ["world_id", "claims"],
    "properties": {
        "schema": {"type": "string"}, "world_id": {"type": "string"}, "run_id": {"type": ["string", "null"]},
        "claims": {"type": "array", "items": {
            "type": "object", "required": ["finding"],
            "properties": {"finding": {"type": "integer"}, "text": {"type": ["string", "null"]},
                           "card": {"type": ["object", "null"]}, "spec": {"type": ["object", "null"]}}}}},
}


def map_run(truth: dict, run: dict) -> dict:
    """Map every claim of one run (INPUT_SCHEMA) on the world of `truth`; returns the mapping output."""
    from .answer_key import schema_errors

    errs = schema_errors(run, INPUT_SCHEMA)
    if errs:
        raise ValueError(f"mapping input: {errs[:5]}")
    if run["world_id"] != truth["world_id"]:
        raise ValueError(f"run is on {run['world_id']}, answer key is {truth['world_id']}")
    names, facts = Names(truth), facts_of(truth)
    rows = []
    for c in sorted(run["claims"], key=lambda c: c["finding"]):
        if c.get("spec"):
            spec = {**parse_claim(None, None, names), **c["spec"], "source": "spec"}
            spec["notes"] = list(c["spec"].get("notes", []))
        else:
            spec = parse_claim(c.get("card"), c.get("text"), names)
        rows.append({"finding": c["finding"], "spec": spec, "key": claim_key(spec),
                     "label": {v: label(spec, facts, v) for v in VIEWS}})
    return {"schema": "claims-mapping", "mapping_version": MAPPING_VERSION, "world_id": truth["world_id"],
            "run_id": run.get("run_id"), "claims": rows,
            "metrics": {v: run_metrics(rows, facts, v) for v in VIEWS},
            "inputs": [{"finding": c["finding"], "text": c.get("text"), "card": c.get("card")}
                       for c in sorted(run["claims"], key=lambda c: c["finding"])]}


# ------------------------------------------------------------------------------------------------ blind audit


# ------------------------------------------------------------------------------------------------ CLI
