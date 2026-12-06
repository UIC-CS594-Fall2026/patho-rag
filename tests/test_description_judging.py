"""Checks for semantic evaluation bookkeeping and evidence validation."""

import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from judge_test_descriptions import (calibration_passed, checked_judgment, evidence_present, fact_scores, paired_outcome,
                                     paired_stats, request_for, validate_judgments)


def fixture():
    item = {"item_id": "one", "qa": [
        {"qa_id": "Q1", "question": "Is necrosis present?", "answer": "no"},
        {"qa_id": "Q2", "question": "What organ?", "answer": "lung"}],
        "a": "Lung without necrosis.", "b": "Lung with necrosis and pink cells."}
    result = {"item_id": "one", "facts": [
        {"qa_ids": ["Q1"], "fact": "Necrosis is absent", "assessable": True, "exclusion_reason": "",
         "a": {"label": "correct", "quote": "without necrosis", "reason": "Explicit negation"},
         "b": {"label": "contradicted", "quote": "with necrosis", "reason": "Opposite polarity"}},
        {"qa_ids": ["Q2"], "fact": "Lung", "assessable": True, "exclusion_reason": "",
         "a": {"label": "correct", "quote": "Lung", "reason": "Same organ"},
         "b": {"label": "correct", "quote": "Lung", "reason": "Same organ"}}],
        "claims_a": [
            {"claim": "Lung", "quote": "Lung", "label": "supported", "qa_ids": ["Q2"], "reason": "Annotated"},
            {"claim": "No necrosis", "quote": "without necrosis", "label": "supported", "qa_ids": ["Q1"], "reason": "Annotated"}],
        "claims_b": [
            {"claim": "Lung", "quote": "Lung", "label": "supported", "qa_ids": ["Q2"], "reason": "Annotated"},
            {"claim": "Necrosis", "quote": "with necrosis", "label": "contradicted", "qa_ids": ["Q1"], "reason": "Opposite"},
            {"claim": "Pink cells", "quote": "pink cells", "label": "unverified", "qa_ids": [], "reason": "Not annotated"}]}
    return item, result


class SemanticJudgingTests(unittest.TestCase):
    def test_empty_uncertainty_reason_does_not_change_label(self):
        item, result = fixture()
        result['facts'][0]['b'] = {'label':'uncertain','quote':'','reason':''}
        raw = {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps({'items':[result]})}]}}]}
        checked, issues = checked_judgment(raw,[item])
        self.assertEqual(checked['items'][0]['facts'][0]['b']['label'],'uncertain')
        self.assertTrue(checked['items'][0]['facts'][0]['b']['reason'])

    def test_shared_source_entries_merge_conservatively(self):
        item, result = fixture()
        extra = copy.deepcopy(result['facts'][0])
        extra['b'] = {'label':'omitted','quote':'','reason':'Missing other part'}
        result['facts'].append(extra)
        raw = {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps({'items':[result]})}]}}]}
        checked, issues = checked_judgment(raw,[item])
        self.assertEqual(len(checked['items'][0]['facts']),2)
        merged = next(f for f in checked['items'][0]['facts'] if 'Q1' in f['qa_ids'])
        self.assertEqual(merged['a']['label'],'correct')
        self.assertEqual(merged['b']['label'],'contradicted')

    def test_skipped_annotation_is_uncertain_for_both(self):
        item, result = fixture()
        result['facts'].pop()
        raw = {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps({'items':[result]})}]}}]}
        checked, issues = checked_judgment(raw,[item])
        fact = next(f for f in checked['items'][0]['facts'] if f['qa_ids']==['Q2'])
        self.assertEqual(fact['a']['label'],'uncertain')
        self.assertEqual(fact['b']['label'],'uncertain')

    def test_unlocated_uncertain_evidence_stays_uncertain(self):
        item, result = fixture()
        result['facts'][0]['b'] = {'label':'uncertain','quote':'Fabricated quote','reason':'Unclear'}
        raw = {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':json.dumps({'items':[result]})}]}}]}
        checked, issues = checked_judgment(raw, [item])
        self.assertEqual(checked['items'][0]['facts'][0]['b']['label'], 'uncertain')
        self.assertEqual(checked['items'][0]['facts'][0]['b']['quote'], '')
        self.assertEqual(len(issues), 1)

    def test_unlocatable_assertion_abstains_without_changing_raw_response(self):
        item, result = fixture()
        result['facts'][0]['b']['quote'] = 'Invented assertion'
        text = json.dumps({'items':[result]})
        raw = {'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':text}]}}]}
        checked, issues = checked_judgment(raw, [item])
        self.assertEqual(checked['items'][0]['facts'][0]['b']['label'], 'uncertain')
        self.assertEqual(len(issues), 1)
        self.assertEqual(raw['candidates'][0]['content']['parts'][0]['text'], text)

    def test_citation_spacing_is_ignored_but_negation_is_preserved(self):
        self.assertTrue(evidence_present('lung tissue', 'lung [R1, R2] tissue'))
        self.assertFalse(evidence_present('necrosis is present', 'necrosis is not present'))

    def test_negation_error_is_a_contradiction_even_with_correct_organ(self):
        item, result = fixture()
        validate_judgments({"items": [result]}, [item])
        before = fact_scores(result, "a", item["qa"])
        after = fact_scores(result, "b", item["qa"])
        self.assertEqual(before["correct_fact_coverage"], 1)
        self.assertEqual(after["correct_fact_coverage"], .5)
        self.assertEqual(after["contradiction_rate"], .5)
        self.assertAlmostEqual(after["unverified_claim_rate"], 1/3)
        self.assertEqual(paired_outcome(before, after), "rag_loss")

    def test_missing_mention_is_not_a_contradiction(self):
        item, result = fixture()
        result["facts"][0]["b"] = {"label": "omitted", "quote": "", "reason": "Not addressed"}
        scores = fact_scores(result, "b", item["qa"])
        self.assertEqual(scores["omission_rate"], .5)
        self.assertEqual(scores["contradiction_rate"], 0)

    def test_every_annotation_is_used_exactly_once(self):
        item, result = fixture()
        result["facts"][1]["qa_ids"] = ["Q1"]
        with self.assertRaises(ValueError):
            validate_judgments({"items": [result]}, [item])

    def test_fabricated_quote_is_rejected(self):
        item, result = fixture()
        result["facts"][0]["a"]["quote"] = "No necrosis seen"
        with self.assertRaises(ValueError):
            validate_judgments({"items": [result]}, [item])

    def test_supported_claim_requires_annotation_evidence(self):
        item, result = fixture()
        result["claims_a"][0]["qa_ids"] = []
        with self.assertRaises(ValueError):
            validate_judgments({"items": [result]}, [item])

    def test_excluded_facts_have_common_denominator_and_no_definite_labels(self):
        item, result = fixture()
        fact = result["facts"][0]
        fact.update(assessable=False, exclusion_reason="Ambiguous annotation")
        for side in ["a", "b"]:
            fact[side] = {"label": "uncertain", "quote": "", "reason": "Not assessable"}
        validate_judgments({"items": [result]}, [item])
        self.assertEqual(fact_scores(result, "a", item["qa"])["assessable_facts"], 1)
        self.assertEqual(fact_scores(result, "b", item["qa"])["assessable_facts"], 1)

    def test_equivalent_annotations_share_one_fact(self):
        item, result = fixture()
        item["qa"].append({"qa_id": "Q3", "question": "Is this lung?", "answer": "yes"})
        result["facts"][1]["qa_ids"].append("Q3")
        validate_judgments({"items": [result]}, [item])
        self.assertEqual(fact_scores(result, "a", item["qa"])["assessable_facts"], 2)
        self.assertEqual(fact_scores(result, "a", item["qa"], {"yes"})["assessable_facts"], 1)

    def test_tradeoff_is_not_automatically_a_win(self):
        left = {"correct_fact_coverage": .3, "contradiction_rate": .1}
        right = {"correct_fact_coverage": .6, "contradiction_rate": .2}
        self.assertEqual(paired_outcome(left, right), "mixed_tradeoff")
        self.assertEqual(paired_outcome(left, copy.copy(left)), "tie")

    def test_macro_average_and_paired_difference(self):
        rows = [{"case": 1, "mode": "image_only", "score": 0},
                {"case": 1, "mode": "rag", "score": 1},
                {"case": 2, "mode": "image_only", "score": 1},
                {"case": 2, "mode": "rag", "score": 1}]
        stats = paired_stats(rows, "score")
        self.assertEqual(stats["image_only_mean"], .5)
        self.assertEqual(stats["paired_mean_difference"], .5)
        self.assertEqual(stats["rag_higher"], 1)

    def test_no_generated_claims_is_undefined_not_zero(self):
        item, result = fixture()
        result["claims_a"] = []
        self.assertIsNone(fact_scores(result, "a", item["qa"])["unverified_claim_rate"])

    def test_blinded_payload_contains_no_image_or_mode(self):
        item, _ = fixture()
        request = request_for([item])
        self.assertEqual(request["generationConfig"]["responseMimeType"], "application/json")
        text = request["contents"][0]["parts"][0]["text"]
        self.assertNotIn('image_only', text)
        self.assertNotIn('inlineData', str(request))


if __name__ == "__main__":
    unittest.main()
