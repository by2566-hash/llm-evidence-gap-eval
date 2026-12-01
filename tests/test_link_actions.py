import unittest

from src.contracts import LinkActions
from test_step2 import E, P


class LinkActionTests(unittest.TestCase):
    def setUp(self):
        self.action = dict(index=0, node=E.node, span=E.span, action="REVOKE", reason="Wrong attribute.")

    def apply(self, *actions):
        return LinkActions(actions=actions).apply(P)

    def test_remove_or_mark_only_the_addressed_link(self):
        self.assertEqual(self.apply().path, P)
        self.assertEqual(self.apply(self.action).path.links, ())
        marked = self.apply({**self.action, "action": "WRONG_ATTRIBUTE"})
        self.assertEqual(marked.path.links[0].verdict, "TRAP_REJECTED")
        self.assertEqual(marked.path.links[0].trap, "WRONG_ATTRIBUTE")
        self.assertEqual(marked.path.graph, P.graph)
        self.assertEqual(marked.actions[0].reason, self.action["reason"])

    def test_reject_invalid_or_ambiguous_targets(self):
        for change in ({"index": 8}, {"node": "wrong"}, {"span": "P9.S1"}, {"index": False}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.apply({**self.action, **change})
        with self.assertRaises(ValueError):
            self.apply(self.action, self.action)
