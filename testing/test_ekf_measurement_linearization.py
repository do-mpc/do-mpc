import sys
import unittest

import casadi as ca
import numpy as np

if '../' not in sys.path:
    sys.path.append('../')

import do_mpc


class TestEKFMeasurementLinearization(unittest.TestCase):
    def check_updates(self, model_type, nonlinear_measurement):
        sample_time = 0.5
        model = do_mpc.model.Model(model_type)
        position = model.set_variable('_x', 'position', (2, 1))
        velocity = model.set_variable('_u', 'velocity', (2, 1))
        if model_type == 'continuous':
            model.set_rhs('position', velocity)
        else:
            model.set_rhs('position', position + sample_time * velocity)
        if nonlinear_measurement:
            model.set_meas('range', ca.sqrt(ca.sumsqr(position)))
        else:
            model.set_meas('projection', position[0] + 2 * position[1])
        model.setup()

        estimator = do_mpc.estimator.EKF(model)
        estimator.settings.t_step = sample_time
        estimator.setup()
        expected_position = np.array([[3.0], [4.0]])
        expected_covariance = np.array([[0.4, 0.1], [0.1, 0.6]])
        estimator.x0 = expected_position
        estimator.P0 = expected_covariance
        estimator.set_initial_guess()
        process_covariance = np.diag([0.02, 0.04])
        measurement_covariance = np.array([[0.09]])
        process_interval = sample_time if model_type == 'continuous' else 1.0

        for control, innovation in [([6.0, -2.0], 0.75),
                                    ([-4.0, 3.0], -0.3),
                                    ([2.0, 1.0], 0.0)]:
            control = np.array(control).reshape(2, 1)
            predicted_position = expected_position + sample_time * control
            predicted_covariance = (
                expected_covariance + process_interval * process_covariance
            )
            if nonlinear_measurement:
                predicted_measurement = np.linalg.norm(predicted_position)
                measurement_jacobian = predicted_position.T / predicted_measurement
            else:
                measurement_jacobian = np.array([[1.0, 2.0]])
                predicted_measurement = measurement_jacobian @ predicted_position
            innovation_covariance = (
                measurement_jacobian @ predicted_covariance @ measurement_jacobian.T
                + measurement_covariance
            )
            gain = np.linalg.solve(
                innovation_covariance, measurement_jacobian @ predicted_covariance
            ).T
            expected_position = predicted_position + gain * innovation
            correction = np.eye(2) - gain @ measurement_jacobian
            expected_covariance = (
                correction @ predicted_covariance @ correction.T
                + gain @ measurement_covariance @ gain.T
            )
            measurement = np.asarray(predicted_measurement + innovation).reshape(1, 1)

            estimate = estimator.make_step(
                measurement, control, process_covariance, measurement_covariance
            )

            np.testing.assert_allclose(estimate, expected_position, rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(
                estimator.P0, expected_covariance, rtol=1e-6, atol=1e-8
            )

    def test_discrete_range_measurement(self):
        self.check_updates('discrete', nonlinear_measurement=True)

    def test_continuous_range_measurement(self):
        self.check_updates('continuous', nonlinear_measurement=True)

    def test_discrete_linear_measurement(self):
        self.check_updates('discrete', nonlinear_measurement=False)

    def test_continuous_linear_measurement(self):
        self.check_updates('continuous', nonlinear_measurement=False)


if __name__ == '__main__':
    unittest.main()
