import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from train_multigpu import run_parallel


class SchedulerTests(unittest.TestCase):
    def test_failure_stops_other_folds_without_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output=directory, folds=5, csv='unused', esm_dir='unused',
                                   contact_dir='unused', vocab='unused', config='unused',
                                   pocket_labels=None, split_dir='unused', epochs=1,
                                   batch_size=128, workers=0, seed=0, lr=.001, threads=2,
                                   scheduler='cosine', eta_min=1e-5, grad_clip=0.,
                                   warmup_epochs=100, warmup_mode='full_online',
                                   deterministic=True, allow_pair_overlap=False)
            failed = Mock(pid=101)
            failed.poll.return_value = 1
            running = [Mock(pid=i) for i in (102, 103, 104)]
            for process in running:
                process.poll.return_value = None
            with patch('train_multigpu.subprocess.Popen', side_effect=[failed] + running) as spawn:
                with self.assertRaisesRegex(RuntimeError, 'Fold 0 failed'):
                    run_parallel(args, [0, 1, 2, 3])
            self.assertEqual(spawn.call_count, 4)
            for call in spawn.call_args_list:
                command = call.args[0]
                self.assertEqual(command[command.index('--warmup-epochs') + 1], '100')
                self.assertEqual(command[command.index('--scheduler') + 1], 'cosine')
                self.assertIn('--deterministic', command)
            for process in running:
                process.terminate.assert_called_once()
                process.wait.assert_called_once()
            self.assertFalse((Path(directory) / 'metrics.json').exists())
            self.assertFalse((Path(directory) / 'fold4').exists())

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'fold0.pt'
            checkpoint.write_text('existing checkpoint')
            with self.assertRaisesRegex(ValueError, 'must be empty'):
                run_parallel(SimpleNamespace(output=directory), [0])
            self.assertEqual(checkpoint.read_text(), 'existing checkpoint')


if __name__ == '__main__':
    unittest.main()
