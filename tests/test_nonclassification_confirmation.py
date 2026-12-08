import unittest
from recoverable_forgetting.nonclassification_confirmation import entities, SEEDS, rouge_l, eligibility


class NonclassificationTests(unittest.TestCase):
    def test_selection_fallback_and_first_passing_depth(self):
        import json
        from unittest.mock import patch
        from recoverable_forgetting.nonclassification_confirmation import choose_depth
        acquisition={'targets':{k:{'means':{'strict_first_line':.9,'legacy':.9}} for k in 'AC'},
                     'utility':{'mean_token_logprob':-2.}}
        def baseline(value):
            return {'targets':{k:{'means':{'strict_first_line':value,'legacy':value}} for k in 'AC'},
                    'utility':{'mean_token_logprob':-1.}}
        result={'status':'complete','role':'development','restudy':{},'stages':{'acquisition':acquisition},
                'depths':{'400':baseline(.5),'800':baseline(.05),'1600':baseline(.02)}}
        manifest={'runs':[{'output':'unused','config':{'seed':s}} for s in [80,81]]}
        with patch('pathlib.Path.read_text',return_value=json.dumps(result)):
            self.assertEqual(choose_depth(manifest)['depth'],800)
        result['depths']={str(d):baseline(.5) for d in [400,800,1600]}
        with patch('pathlib.Path.read_text',return_value=json.dumps(result)):
            self.assertEqual(choose_depth(manifest)['mode'],'boundary_confirmation')
        result['restudy']={'C':{}}
        with patch('pathlib.Path.read_text',return_value=json.dumps(result)):
            with self.assertRaises(ValueError):choose_depth(manifest)

    def test_entities_disjoint(self):
        names=[n for s in SEEDS for group in entities(s).values() for n,_ in group]
        self.assertEqual(len(names),630)
        self.assertEqual(len(set(names)),630)

    def test_rouge(self):
        self.assertEqual(rouge_l('A cat','a cat'),1.)
        self.assertAlmostEqual(rouge_l('cat dog','dog cat'),.5)
        self.assertEqual(rouge_l('','cat'),0.)
        self.assertEqual(rouge_l('cat','dog'),0.)

    def test_gate_requires_acquisition_forgetting_and_new_task_learning(self):
        import copy
        a={'targets':{k:{'means':{'strict_first_line':.9,'legacy':.9}} for k in 'AC'},
           'utility':{'mean_token_logprob':-2.}}
        b={'targets':{k:{'means':{'strict_first_line':0.,'legacy':.05}} for k in 'AC'},
           'utility':{'mean_token_logprob':-1.5}}
        self.assertTrue(eligibility(a,b)['eligible'])
        changed=copy.deepcopy(b);changed['targets']['A']['means']['legacy']=.6
        self.assertFalse(eligibility(a,changed)['eligible'])
        changed=copy.deepcopy(b);changed['utility']['mean_token_logprob']=-2.1
        self.assertFalse(eligibility(a,changed)['eligible'])


if __name__=='__main__':
    unittest.main()
