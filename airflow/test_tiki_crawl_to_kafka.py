import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapter.post_event import to_post_event
from airflow.exceptions import AirflowException
from airflow.sdk.exceptions import AirflowFailException
from streaming.schema import ParsedRecord, parse_record

import tiki_crawl_to_kafka as pipeline


class TikiCrawlToKafkaTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(pipeline, 'DATA_ROOT', self.data))
        self.params = {
            'domains': ['all'],
            'mode': 'search',
            'targets': None,
            'skip_media': False,
            'max_products': 40,
            'per_target': 10,
            'pages': 2,
        }
        self.enterContext(patch.object(pipeline, 'get_current_context', return_value={'params': self.params}))

    def test_task_order_concurrency_and_retry(self):
        dag = pipeline.dag
        self.assertEqual(dag.dag_id, 'tiki_crawl_to_kafka')
        self.assertEqual(set(dag.task_ids), {'run_tiki_crawler', 'check_output', 'publish_kafka'})
        self.assertEqual(dag.get_task('check_output').upstream_task_ids, {'run_tiki_crawler'})
        self.assertEqual(dag.get_task('publish_kafka').upstream_task_ids, {'check_output'})
        self.assertEqual(dag.max_active_runs, 1)
        self.assertFalse(dag.catchup)
        self.assertIsNone(pipeline.schedule)
        self.assertEqual(dag.timezone.name, 'Asia/Ho_Chi_Minh')
        self.assertEqual(dag.get_task('run_tiki_crawler').retries, 0)
        self.assertEqual(dag.get_task('publish_kafka').retries, 1)

    def test_output_file_isolated_under_tiki_directory(self):
        self.assertEqual(pipeline.output_file(), self.data / 'tiki' / 'posts.jsonl')
        self.assertEqual(pipeline.output_file('fixture'), self.data / 'tiki_fixture' / 'posts.jsonl')

    def test_fixture_mode_writes_reusable_tiki_sample_and_adapts_to_minio_uri(self):
        self.params['mode'] = 'fixture'
        with self.assertRaisesRegex(AirflowFailException, 'Unsupported Tiki crawl mode'):
            pipeline.tiki_command(self.params, self.data / 'tiki')

        first = pipeline.run_tiki_crawler()
        path = Path(pipeline.check_output(first))
        self.assertEqual(path, self.data / 'tiki_fixture' / 'posts.jsonl')
        self.assertEqual(first['previous_size'], 0)
        self.assertEqual(path.read_bytes(), pipeline.FIXTURE)

        second = pipeline.run_tiki_crawler()
        self.assertEqual(second['previous_size'], len(pipeline.FIXTURE))
        self.assertEqual(pipeline.check_output(second), str(path))
        self.assertEqual(path.read_bytes(), pipeline.FIXTURE)

        lines = path.read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(lines), 2)
        for idx, line in enumerate(lines, start=1):
            row = json.loads(line)
            event = to_post_event(
                row,
                event_id=f'tiki-fix-{idx}',
                replay_run_id='run-fix',
                ingested_at='2026-12-17T11:50:00Z',
                media_uri_prefix='s3://posts-media/',
            )
            self.assertEqual(event['content_type'], 'text_image')
            self.assertTrue(event['media_items'][0]['path'].startswith('s3://posts-media/Tiki_'))
            self.assertIsInstance(parse_record(json.dumps(event, ensure_ascii=False)), ParsedRecord)

    def test_domain_mode_command_and_skip_media(self):
        self.params.update(domains=['healthcare', 'cosmetics'], mode='both', skip_media=True,
                           max_products=60, per_target=15, pages=3)
        with patch.object(pipeline.subprocess, 'run') as run:
            result = pipeline.run_tiki_crawler()
        self.assertEqual(result['previous_size'], 0)
        run.assert_called_once_with(
            [
                pipeline.RUNTIME, '-u', 'tiki.py',
                '--out', str(self.data / 'tiki'),
                '--max-products', '60',
                '--per-target', '15',
                '--pages', '3',
                '--skip-media',
                '--mode', 'both',
                '--domain', 'healthcare',
                '--domain', 'cosmetics',
            ],
            cwd=pipeline.CRAWLER_DIR,
            check=True,
            timeout=900,
        )

    def test_custom_targets_and_validation_errors(self):
        keyword = 'keyword; echo example'
        self.params.update(targets=[keyword])
        error = subprocess.CalledProcessError(2, [keyword])
        with patch.object(pipeline.subprocess, 'run', side_effect=error) as run:
            with self.assertRaisesRegex(AirflowFailException, '^tiki exited with code 2$'):
                pipeline.run_tiki_crawler()
        self.assertEqual(run.call_args.args[0][-2:], ['--', keyword])

        self.params['targets'] = ['  ']
        with self.assertRaisesRegex(AirflowFailException, 'non-empty Tiki keywords'):
            pipeline.tiki_command(self.params, self.data / 'tiki')

        self.params.update(targets=None, domains=['unknown'])
        with self.assertRaisesRegex(AirflowFailException, 'Unsupported Tiki domain'):
            pipeline.tiki_command(self.params, self.data / 'tiki')

    def test_check_output_validates_growth_and_errors(self):
        with self.assertRaisesRegex(AirflowFailException, 'Cannot read Tiki'):
            pipeline.check_output({'previous_size': 0})

        path = pipeline.output_file()
        path.parent.mkdir(parents=True)
        path.write_bytes(b'{"post_id":"tiki:1"}\n')
        self.assertEqual(pipeline.check_output({'previous_size': 0}), str(path))
        with self.assertRaisesRegex(AirflowFailException, 'shrank'):
            pipeline.check_output({'previous_size': 999})

    def test_producer_command_and_exit_codes(self):
        path = str(self.data / 'tiki' / 'posts.jsonl')
        with patch.dict(os.environ, {'KAFKA_BOOTSTRAP_SERVERS': 'kafka:19092', 'AIRFLOW_MEDIA_URI_PREFIX': ''}):
            with patch.object(pipeline.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run:
                pipeline.publish_kafka(path)
            run.assert_called_once_with(
                [pipeline.RUNTIME, '-u', '-m', 'producer', '--input', path, '--topic', 'posts.raw',
                 '--bootstrap-servers', 'kafka:19092', '--adapt', '--media-uri-prefix', 's3://posts-media/'],
                cwd=pipeline.PROJECT_ROOT, timeout=1200,
            )
        with patch.dict(
            os.environ,
            {'KAFKA_BOOTSTRAP_SERVERS': 'kafka:19092', 'AIRFLOW_MEDIA_URI_PREFIX': 's3://custom-bucket/'},
        ):
            with patch.object(pipeline.subprocess, 'run', return_value=SimpleNamespace(returncode=0)) as run:
                pipeline.publish_kafka(path)
            run.assert_called_once_with(
                [pipeline.RUNTIME, '-u', '-m', 'producer', '--input', path, '--topic', 'posts.raw',
                 '--bootstrap-servers', 'kafka:19092', '--adapt', '--media-uri-prefix', 's3://custom-bucket/'],
                cwd=pipeline.PROJECT_ROOT, timeout=1200,
            )
        with patch.object(pipeline.subprocess, 'run', return_value=SimpleNamespace(returncode=2)):
            pipeline.publish_kafka(path)  # skipped non-event rows only warn
        for code, error in [(1, AirflowException)]:
            with self.subTest(code=code), patch.object(
                pipeline.subprocess, 'run', return_value=SimpleNamespace(returncode=code),
            ):
                with self.assertRaises(error) as raised:
                    pipeline.publish_kafka(path)
                self.assertIs(type(raised.exception), error)


if __name__ == '__main__':
    unittest.main()
