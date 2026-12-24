import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from airflow.exceptions import AirflowException
from airflow.sdk.exceptions import AirflowFailException

import crawl_to_kafka as pipeline


class CrawlToKafkaTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(pipeline, 'DATA_ROOT', self.data))
        self.params = {'crawler': 'fixture', 'targets': None, 'source_file': None,
                       'skip_media': False, 'scrolls': None}
        self.enterContext(patch.object(pipeline, 'get_current_context', return_value={'params': self.params}))

    def test_task_order_concurrency_and_retry(self):
        dag = pipeline.dag
        self.assertEqual(set(dag.task_ids), {'run_crawler', 'check_output', 'publish_kafka'})
        self.assertEqual(dag.get_task('check_output').upstream_task_ids, {'run_crawler'})
        self.assertEqual(dag.get_task('publish_kafka').upstream_task_ids, {'check_output'})
        self.assertEqual(dag.max_active_runs, 1)
        self.assertFalse(dag.catchup)
        self.assertIsNone(pipeline.schedule)
        self.assertEqual(dag.timezone.name, 'Asia/Ho_Chi_Minh')
        self.assertEqual(dag.get_task('run_crawler').retries, 0)
        self.assertEqual(dag.get_task('publish_kafka').retries, 1)

    def test_fixture_reuses_output_for_publish_without_rewriting(self):
        first = pipeline.run_crawler()
        path = Path(pipeline.check_output(first))
        self.assertEqual(first['previous_size'], 0)
        self.assertEqual(path.read_bytes(), pipeline.FIXTURE)
        second = pipeline.run_crawler()
        self.assertEqual(second['previous_size'], len(pipeline.FIXTURE))
        self.assertEqual(pipeline.check_output(second), str(path))
        self.assertEqual(path.read_bytes(), pipeline.FIXTURE)

    def test_output_missing_and_permission_error(self):
        result = {'crawler': 'fixture', 'previous_size': 0}
        with self.assertRaisesRegex(AirflowFailException, 'Cannot read'):
            pipeline.check_output(result)
        with patch.object(pipeline, 'jsonl_size', side_effect=PermissionError('denied')):
            with self.assertRaisesRegex(AirflowFailException, 'denied'):
                pipeline.check_output(result)

    def test_feed_uses_cli_with_headless_and_output_directory(self):
        self.params.update(crawler='fb_feed', targets=['https://www.facebook.com/groups/example'],
                           skip_media=True, scrolls=2)
        with patch.object(pipeline.subprocess, 'run') as run:
            pipeline.run_crawler()
        run.assert_called_once_with(
            [pipeline.RUNTIME, '-u', 'fb_feed.py', '--out', str(self.data / 'fb_feed'), '--skip-media',
             '--headless', '--scrolls', '2', '--', 'https://www.facebook.com/groups/example'],
            cwd=pipeline.CRAWLER_DIR, check=True, timeout=900,
        )

    def test_ad_keyword_remains_one_argument_and_errors_hide_argv(self):
        keyword = 'keyword; echo example'
        self.params.update(crawler='ad_library', targets=[keyword])
        error = subprocess.CalledProcessError(7, [keyword])
        with patch.object(pipeline.subprocess, 'run', side_effect=error) as run:
            with self.assertRaisesRegex(AirflowFailException, '^ad_library exited with code 7$'):
                pipeline.run_crawler()
        self.assertEqual(run.call_args.args[0][-2:], ['--', keyword])

    def test_source_file_is_resolved_inside_shared_storage(self):
        self.params.update(crawler='crawl_posts', source_file='../other.txt')
        with self.assertRaisesRegex(AirflowFailException, 'source filename'):
            pipeline.crawler_command(self.params, self.data)
        sources = self.data / 'sources'
        sources.mkdir()
        source = sources / 'sample.txt'
        source.touch()
        self.params['source_file'] = source.name
        self.assertEqual(pipeline.crawler_command(self.params, self.data)[-2:], ['--', str(source.resolve())])

    def test_producer_command_and_exit_codes(self):
        path = str(self.data / 'fixture' / 'posts.jsonl')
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
