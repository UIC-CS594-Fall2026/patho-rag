"""Reader pilot checks: isolation, abstention, evidence and exact scoring."""

import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_description_reader import DEFAULT_MODEL, calibration_cases, normalize, request_for, score_answer, validate_answers


def response(answers):
    return {'modelVersion':DEFAULT_MODEL,'candidates':[{'finishReason':'STOP',
            'content':{'parts':[{'text':json.dumps({'answers':answers})}]}}]}


class DescriptionReaderTests(unittest.TestCase):
    def test_calibration_variant_does_not_relax_benchmark_exact_match(self):
        examples=calibration_cases()
        self.assertIn('lung tissue',examples[0]['acceptable_answers']['Q1'])
        self.assertNotIn('acceptable_answers',examples[1])
        self.assertEqual(score_answer('lung tissue','lung')['exact_match'],0)
        self.assertAlmostEqual(score_answer('lung tissue','lung')['token_f1'],2/3)

    def test_gold_answer_is_not_in_question_payload(self):
        request=request_for('Lung is shown.',[{'qid':'Q1','question':'Which organ?','answer':'hidden target'}])
        payload=json.loads(request['contents'][0]['parts'][0]['text'])
        self.assertEqual(payload['questions'],[{'qid':'Q1','question':'Which organ?'}])

    def test_no_image_or_reference_context_is_sent(self):
        request=request_for('Lung is shown.',[{'qid':'Q1','question':'Which organ?'}])
        self.assertEqual(set(json.loads(request['contents'][0]['parts'][0]['text'])),{'description','questions'})

    def test_valid_copied_answer(self):
        request=request_for('Lung is shown.',[{'qid':'Q1','question':'Which organ?'}])
        value=response([{'qid':'Q1','status':'answered','answer':'lung','quote':'Lung is shown.'}])
        self.assertEqual(validate_answers(value,request)['answers'][0]['answer'],'lung')

    def test_blank_description_rejects_asserted_answer(self):
        request=request_for('',[{'qid':'Q1','question':'Is this lung?'}])
        value=response([{'qid':'Q1','status':'answered','answer':'yes','quote':'lung'}])
        with self.assertRaises(ValueError):validate_answers(value,request)

    def test_unknown_must_not_contain_an_answer_or_quote(self):
        request=request_for('',[{'qid':'Q1','question':'Which organ?'}])
        value=response([{'qid':'Q1','status':'unknown','answer':'unknown','quote':''}])
        validate_answers(value,request)
        value['candidates'][0]['content']['parts'][0]['text']=json.dumps({'answers':[{'qid':'Q1','status':'unknown','answer':'lung','quote':''}]})
        with self.assertRaises(ValueError):validate_answers(value,request)

    def test_open_answer_cannot_be_invented_from_question(self):
        request=request_for('Tissue is shown.',[{'qid':'Q1','question':'Is this liver or which organ?'}])
        value=response([{'qid':'Q1','status':'answered','answer':'liver','quote':'Tissue is shown.'}])
        with self.assertRaises(ValueError):validate_answers(value,request)

    def test_omitted_or_duplicate_question_ids_are_rejected(self):
        request=request_for('',[{'qid':'Q1','question':'Which organ?'},{'qid':'Q2','question':'Which stain?'}])
        answer={'qid':'Q1','status':'unknown','answer':'unknown','quote':''}
        for answers in [[answer],[answer,copy.copy(answer)]]:
            with self.assertRaises(ValueError):validate_answers(response(answers),request)

    def test_unknown_counts_as_wrong_including_binary_questions(self):
        self.assertEqual(score_answer('unknown','no',True),{'exact_match':0.0,'token_f1':0.0})

    def test_normalization_and_token_f1(self):
        self.assertEqual(normalize('The LUNG.'),'lung')
        self.assertEqual(score_answer('lung','The lung')['exact_match'],1)
        self.assertAlmostEqual(score_answer('lung tissue','lung')['token_f1'],2/3)

    def test_truncated_response_is_rejected(self):
        request=request_for('',[{'qid':'Q1','question':'Which organ?'}])
        value=response([]);value['candidates'][0]['finishReason']='MAX_TOKENS'
        with self.assertRaises(ValueError):validate_answers(value,request)


if __name__=='__main__':unittest.main()
