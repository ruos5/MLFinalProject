"""Automatic object-type condition: vocabulary from the records, detection in the query head, any-of match."""
from src.object_type import (CRITERION, add_object_type_criteria, build_vocabulary, detect_terms, record_matches,
                             record_terms)

SCROLL = {"classification": "Paintings", "objectName": "Hanging scroll", "medium": "Hanging scroll; ink and color on paper"}
PRINT = {"classification": "Prints", "objectName": "Print", "medium": "Woodblock print; ink and color on paper"}
PHOTO = {"classification": "Photographs", "objectName": "Photograph", "medium": "Albumen silver print from glass negative"}
BRONZE = {"classification": "Sculpture-Bronze", "objectName": "Statuette", "medium": "Bronze"}
TEACUP = {"classification": "Ceramics-Porcelain", "objectName": "Teacup", "medium": "Soft-paste porcelain"}


class _DS:
    def __init__(self, records):
        self._r = dict(enumerate(records))
        self.object_ids = sorted(self._r)

    def load_metadata(self, oid):
        return self._r[oid]


def test_record_terms_split_into_types_and_qualifiers():
    assert record_terms(SCROLL) == ({"painting", "hanging scroll"}, {"hanging scroll", "scroll"})
    assert record_terms(BRONZE) == ({"sculpture", "statuette"}, {"bronze"})
    types, quals = record_terms(PRINT)
    assert types == {"print"} and quals == {"woodblock print", "print"}
    assert "ink" not in quals                         # only the phrase before the first preposition / separator
    assert record_terms(None) == (set(), set()) and record_terms({}) == (set(), set())


def test_vocabulary_needs_at_least_two_records():
    vocab = build_vocabulary(_DS([SCROLL, SCROLL, PRINT, PRINT, PHOTO, BRONZE]))
    assert {"hanging scroll", "painting", "print"} <= set(vocab["types"])
    assert "woodblock print" in vocab["qualifiers"]
    assert "print" not in vocab["qualifiers"]                      # already a type term
    assert "statuette" not in vocab["types"] and "bronze" not in vocab["qualifiers"]     # one record only
    assert vocab["types"] == sorted(vocab["types"]) and vocab["qualifiers"] == sorted(vocab["qualifiers"])


def test_only_the_query_head_is_scanned():
    vocab = {"types": ["hanging scroll", "painting", "photograph", "print", "vase"], "qualifiers": ["scroll", "woodblock print"]}
    assert detect_terms("a Chinese hanging scroll of mountains and streams painted in ink", vocab) == ["hanging scroll"]
    assert detect_terms("a still life with flowers in a vase", vocab) == []          # the vase is depicted, not requested
    assert detect_terms("a black and white photograph of a rocky canyon", vocab) == ["photograph"]
    assert detect_terms("cherry blossoms in bloom", vocab) == []


def test_type_terms_are_kept_beside_a_longer_qualifier():
    vocab = {"types": ["print"], "qualifiers": ["woodblock print"]}
    terms = detect_terms("a woodblock print page of bamboo and flowers", vocab)
    assert terms == ["print", "woodblock print"]
    leaf = {"classification": "Prints", "objectName": "Print", "medium": "Individual leaf from a printed book; ink and color on paper"}
    assert record_matches(leaf, terms)[0] == "pass"                # a print that is not catalogued as a woodblock print


def test_any_of_matching_against_a_record():
    assert record_matches(SCROLL, ["hanging scroll"])[0] == "pass"
    assert record_matches(PRINT, ["hanging scroll"])[0] == "fail"            # the poster's failure case
    assert record_matches(PHOTO, ["photograph"])[0] == "pass"                # classification says Photographs
    assert record_matches(TEACUP, ["cup", "saucer"])[0] == "pass"            # 'cup' inside 'teacup'; any-of
    assert record_matches(BRONZE, ["sculpture", "marble"])[0] == "pass"      # any-of, not all-of
    assert record_matches({"title": "x"}, ["print"])[0] == "unknown"         # no type fields -> unknown (counts as fail)


def test_queries_are_copied_not_mutated_and_keep_existing_criteria():
    ds = _DS([SCROLL, SCROLL, PRINT, PRINT])
    qs = [{"query_id": "a", "text": "a Chinese hanging scroll of mountains", "required_criteria": {"culture_contains": "China"}},
          {"query_id": "b", "text": "cherry blossoms in bloom"}]
    out, info = add_object_type_criteria(qs, ds)
    assert out[0]["required_criteria"] == {"culture_contains": "China", CRITERION: ["hanging scroll"]}
    assert qs[0]["required_criteria"] == {"culture_contains": "China"}        # original untouched
    assert "required_criteria" not in out[1]
    assert info["n_queries_with_condition"] == 1 and info["conditions"] == {"a": ["hanging scroll"]}


def test_checker_applies_the_derived_condition(make_ctx, dataset, target, query):
    ck = make_ctx().checker
    meta = dataset.load_metadata(target)
    own = sorted(set().union(*record_terms(meta)))
    assert own, "fixture record has no object-type terms"
    assert ck.check(dict(query, required_criteria={CRITERION: own[:1]}), target, 0.9)["OBL_CRITERIA"]["status"] == "pass"
    assert ck.check(dict(query, required_criteria={CRITERION: ["zzz-not-a-type"]}), target, 0.9)["OBL_CRITERIA"]["status"] == "fail"
