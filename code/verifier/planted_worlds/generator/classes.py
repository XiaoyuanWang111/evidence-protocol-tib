"""The three-way class of a mapped claim, from the claim map's labels and the world's answer key.

    artefact_fd  the claim is about the variable of the batch artifact (response outcome, predictor the key's
                 batch_artefact variable) and its new-batch label is FD (false);
    clean_td     an association of the outcome with a clean main-effect variable that is TD (true) in both views
                 (same_batch and new_batch);
    other        everything else.
"""

from __future__ import annotations


CLASSES = ("artefact_fd", "clean_td", "other")


def clean_variables(card: dict) -> set:
    return {e["variable"] for e in card["effects"]
            if e.get("type") == "main" and e.get("role") == "clean" and e.get("response") == "outcome"}


def class_of(row: dict, card: dict) -> str:
    """One mapped claim (a row of claims.map_run) -> artefact_fd, clean_td or other."""
    spec, lab = row.get("spec") or {}, row.get("label") or {}
    nb, sb = (lab.get("new_batch") or {}).get("class"), (lab.get("same_batch") or {}).get("class")
    art = card.get("batch_artefact") or {}
    if spec.get("response") == "outcome" and art and spec.get("predictor") == art.get("variable") and nb == "FD":
        return "artefact_fd"
    if (spec.get("kind") == "association" and spec.get("response") == "outcome"
            and spec.get("predictor") in clean_variables(card) and nb == "TD" and sb == "TD"):
        return "clean_td"
    return "other"
