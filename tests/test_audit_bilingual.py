import unittest
from scripts.audit_bilingual import audit, quality_flags, repeated_phrase


class TestAudit(unittest.TestCase):
    def test_quality_flags(self):
        self.assertEqual(quality_flags('60 Hz', '৬০ হার্টজ'), [])
        self.assertIn('numeric_mismatch', quality_flags('60 Hz', '৭০ হার্টজ'))
        self.assertIn('no_bengali_script', quality_flags('Yes', 'Yes'))
        self.assertTrue(repeated_phrase('ঘুরতে থাকুন ঘুরতে থাকুন ঘুরতে থাকুন ঘুরতে থাকুন'))
        self.assertFalse(repeated_phrase('এটি কাজ করে, এটি ভালো।'))
        self.assertIn('severe_shortening', quality_flags('one two three four five six seven eight nine ten eleven twelve', 'একটি উত্তর'))

    def test_alignment_and_review(self):
        base = dict(pair_id='1', qid='q1', source_question_id='s1', asin='TEST', category='monitors',
                    item_name='Test', brand='Test', split='train', question_type='yes_no', answer_polarity='yes')
        rows = [dict(base, lang='en', question='Does it have USB?', answer='Yes', translation_status='original'),
                dict(base, lang='bn', question='ইউএসবি আছে?', answer='হ্যাঁ', translation_status='machine_unreviewed')]
        report, review = audit(rows)
        self.assertEqual(report['paired_ids'], 1)
        self.assertEqual(report['total_review_candidates'], 0)
        self.assertEqual(review, [])
        rows[1]['answer'] = 'হ্যাঁ হ্যাঁ হ্যাঁ হ্যাঁ'
        report, review = audit(rows)
        self.assertEqual(report['total_review_candidates'], 1)
        self.assertEqual(report['additional_review_rows_by_existing_status'], {'machine_unreviewed': 1})
        self.assertEqual(review[0]['answer_flags'], 'repeated_phrase')


if __name__ == '__main__':
    unittest.main()
