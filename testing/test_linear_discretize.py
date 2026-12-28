import unittest

import numpy as np
from scipy.signal import cont2discrete

import do_mpc


class TestLinearModelDiscretize(unittest.TestCase):
    def test_matrices_match_scipy_with_feedthrough(self):
        A = np.array([[0.0, 1.0], [-2.0, -3.0]])
        B = np.array([[0.0], [1.0]])
        C = np.array([[1.0, 0.0]])
        D = np.array([[2.0]])

        model = do_mpc.model.LinearModel('continuous')
        model.set_variable('_x', 'x', shape=(2, 1))
        model.set_variable('_u', 'u')
        model.setup(A, B, C, D)

        # zoh keeps D as it is, bilinear changes it.
        for method in ('zoh', 'bilinear'):
            with self.subTest(method=method):
                discrete = model.discretize(t_step=0.1, conv_method=method)
                Ad, Bd, Cd, Dd, _ = cont2discrete((A, B, C, D), 0.1, method)

                np.testing.assert_allclose(discrete.sys_A, Ad)
                np.testing.assert_allclose(discrete.sys_B, Bd)
                np.testing.assert_allclose(discrete.sys_C, Cd)
                np.testing.assert_allclose(discrete.sys_D, Dd)


if __name__ == '__main__':
    unittest.main()
