import unittest
from unittest.mock import patch

from backend.core.admission import Admission
from backend.core.exceptions import ServiceError


class AdmissionTests(unittest.TestCase):
    def test_window_expiry_owner_scope_and_recovery(self):
        a = Admission()
        with (
            patch("backend.core.admission.monotonic") as clock,
            patch.dict("os.environ", VIDEOMIND_USER_VIDEO_RPM="1"),
        ):
            clock.return_value = 0
            with self.assertRaises(RuntimeError), a.request("u", "VIDEO"):
                raise RuntimeError
            self.assertFalse(a.active)
            clock.return_value = 22
            with self.assertRaises(ServiceError) as error, a.request("u", "VIDEO"):
                self.fail()
            self.assertEqual(error.exception.headers["Retry-After"], "38")
            with a.request("u", "CHAT"), a.request("v", "VIDEO"):
                self.assertEqual(len(a.active), 2)
            clock.return_value = 100
            with a.request("u", "VIDEO"):
                self.assertEqual(len(a.recent), 1)
