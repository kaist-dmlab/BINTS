"""CPU-only tests of real BINTS and conventional baseline loader entry points."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from data_loader import _make_loader, _make_windowing_and_loader


def inputs(days, cycle, features):
    return torch.arange(days * cycle * features, dtype=torch.float64).reshape(days, cycle, features)


def train_only_stats(source, validation_start):
    train = source[:validation_start].reshape(-1, source.shape[-1]).numpy()
    return train.mean(0), train.std(0)


def raw(tensor, mean, std):
    arr = tensor.numpy().reshape(len(tensor), -1, len(mean))
    return np.rint(arr * std + mean).astype(np.int64)


class ChronologicalSplitTests(unittest.TestCase):
    def check_forecast_ids(self, data, train, validation, test, lookback, forecast, validation_start, test_start):
        mean, std = train_only_stats(data, validation_start)
        # Check each window against independently enumerated chronological
        # targets. The first feature uniquely identifies timestamps.
        for values, target_start, target_stop in (
            (train, lookback, validation_start),
            (validation, validation_start, test_start),
            (test, test_start + lookback, len(data)),
        ):
            expected = np.stack([
                data[i:i+forecast].reshape(-1, data.shape[-1]).numpy()
                for i in range(target_start, target_stop - forecast + 1)
            ])
            np.testing.assert_array_equal(raw(values, mean, std), expected)
        train_ids = set(raw(train, mean, std)[..., 0].ravel())
        val_ids = set(raw(validation, mean, std)[..., 0].ravel())
        test_ids = set(raw(test, mean, std)[..., 0].ravel())
        self.assertFalse(train_ids & val_ids)
        self.assertFalse(train_ids & test_ids)
        self.assertFalse(val_ids & test_ids)
        self.assertEqual(len(train), validation_start - lookback - forecast + 1)
        self.assertEqual(len(validation), test_start - validation_start - forecast + 1)
        self.assertEqual(len(test), len(data) - test_start - lookback - forecast + 1)

    def test_main_loader_target_timestamps_and_return_contract(self):
        for days, cycle, lookback, forecast in ((40, 2, 2, 3), (80, 3, 4, 7), (30, 1, 1, 1)):
            with self.subTest(days=days, cycle=cycle, lookback=lookback, forecast=forecast):
                node = inputs(days, cycle, 2)
                edge = inputs(days, cycle, 3) * 1.5 + 3
                complex_data = torch.cat((node, edge), dim=-1)
                # Use only integer-valued distinct features for oracle incl. edges.
                complex_data = complex_data * 2
                test_start = days - int(days * .25)
                validation_start = int(test_start * .8)
                train, test, val, pretest_targets, test_targets = _make_loader(
                    4, node, edge, complex_data, lookback, forecast, .25, cycle, .8
                )
                self.check_forecast_ids(complex_data, train.dataset.tensors[-1], val.dataset.tensors[-1],
                                        test_targets, lookback, forecast, validation_start, test_start)
                # Retain original test partition and fourth return shape.
                self.assertEqual(len(pretest_targets), test_start - lookback - forecast + 1)
                torch.testing.assert_close(test.dataset.tensors[-1], test_targets)
                mean, std = train_only_stats(complex_data, validation_start)
                val_first_context = raw(val.dataset.tensors[2], mean, std)[0]
                np.testing.assert_array_equal(val_first_context, complex_data[validation_start-lookback:validation_start].reshape(-1, complex_data.shape[-1]))

    def test_baseline_loader_target_timestamps(self):
        data = inputs(40, 2, 3)
        train, test, val, test_targets = _make_windowing_and_loader(
            "nyc", "DLinear", 4, data, 2, 3, .25, .8, 2
        )
        self.check_forecast_ids(data, train.dataset.tensors[1], val.dataset.tensors[1],
                                test_targets, 2, 3, 24, 30)
        self.assertEqual(len(test.dataset.tensors), 1)
        self.assertEqual(len(test.dataset), len(test_targets))

    def test_validation_only_perturbation_cannot_change_train_main_loader(self):
        data = inputs(40, 2, 2)
        altered = data.clone()
        altered[24:30] += 10000

        def get_loaders(t):
            return _make_loader(4, t, t + 10, torch.cat((t,t+10), dim=-1), 2, 3, .25, 2, .8)

        train1,test1,_,_,_ = get_loaders(data)
        train2,test2,_,_,_ = get_loaders(altered)
        for original, changed in zip(train1.dataset.tensors, train2.dataset.tensors):
            torch.testing.assert_close(original, changed, atol=0, rtol=0)
        # Test normalization is also invariant; no test refitting or new test contexts.
        for original, changed in zip(test1.dataset.tensors, test2.dataset.tensors):
            torch.testing.assert_close(original, changed, atol=0, rtol=0)

    def test_validation_only_perturbation_cannot_change_train_baseline_loader(self):
        data = inputs(40, 2, 2)
        altered = data.clone()
        altered[24:30] += 10000
        make = lambda t: _make_windowing_and_loader("nyc", "DLinear", 4, t, 2, 3, .25, .8, 2)
        train1,test1,_,test_y1 = make(data)
        train2,test2,_,test_y2 = make(altered)
        for original, changed in zip(train1.dataset.tensors, train2.dataset.tensors):
            torch.testing.assert_close(original, changed, atol=0, rtol=0)
        torch.testing.assert_close(test1.dataset.tensors[0], test2.dataset.tensors[0], atol=0, rtol=0)
        torch.testing.assert_close(test_y1, test_y2, atol=0, rtol=0)

    def test_calendar_model_windows_align_with_value_windows(self):
        data = inputs(40, 2, 1)
        calendar = np.arange(40, dtype=np.float64)[:, None] * 3
        with patch("data_loader._get_time_features", return_value=calendar):
            train, test,val,_ = _make_windowing_and_loader("nyc","Autoformer",4,data,2,3,.25,.8,2)
        mean,std = calendar[:24].mean(0),calendar[:24].std(0)
        # Existing repeated-day mark convention is retained; our test checks
        # chronology rather than changing how marks are arranged within cycles.
        self.assertEqual(len(train.dataset.tensors), 4)
        self.assertEqual(len(val.dataset.tensors), 4)
        self.assertEqual(len(test.dataset.tensors), 4)
        train_targets = set(raw(train.dataset.tensors[3], mean, std).ravel())
        val_targets = set(raw(val.dataset.tensors[3], mean, std).ravel())
        test_targets = set(raw(test.dataset.tensors[3], mean, std).ravel())
        self.assertEqual(train_targets, set(calendar[2:24].ravel()))
        self.assertEqual(val_targets, set(calendar[24:30].ravel()))
        self.assertEqual(test_targets, set(calendar[32:].ravel()))
        self.assertFalse(train_targets & val_targets)

    def test_short_validation_period_is_rejected_explicitly(self):
        data = inputs(24, 1, 1)
        with self.assertRaisesRegex(ValueError, "not enough days"):
            _make_windowing_and_loader("nyc", "DLinear", 4, data, 2, 5, .3, .8, 1)


if __name__ == "__main__":
    unittest.main()
