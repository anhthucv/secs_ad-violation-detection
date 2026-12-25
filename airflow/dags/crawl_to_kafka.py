import json
import logging
import os
import stat
import subprocess
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit

import pendulum
from airflow.exceptions import AirflowException
from airflow.sdk import DAG, Param, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path('/opt/se363')
CRAWLER_DIR = PROJECT_ROOT / 'crawler'
DATA_ROOT = Path('/opt/airflow/data')
RUNTIME = '/opt/se363-venv/bin/python'
CRAWLERS = ('fixture', 'fb_feed', 'ad_library', 'crawl_posts')
CRAWL_TIMEOUT = timedelta(minutes=15)
PUBLISH_TIMEOUT = timedelta(minutes=20)
FIXTURE = (
    b'{"post_id":"airflow-fixture:1","platform":"fixture","post_text":"Airflow sample 1",'
    b'"media_path":null,"likes":0,"label":null}\n'
    b'{"post_id":null,"platform":"fixture","post_text":"Airflow sample 2",'
    b'"media_path":null,"likes":null,"label":null}\n'
)


def output_file(crawler):
    if crawler not in CRAWLERS:
        raise AirflowFailException('Unsupported crawler')
    return DATA_ROOT / crawler / 'posts.jsonl'


def source_path(filename):
    if not filename or Path(filename).name != filename:
        raise AirflowFailException('Use a source filename in the shared sources directory')
    sources = DATA_ROOT / 'sources'
    path = (sources / filename).resolve()
    if path.parent != sources.resolve() or not path.is_file():
        raise AirflowFailException('Source file is missing or outside the shared sources directory')
    return path


def is_feed_url(value):
    try:
        url = urlsplit(value)
        return (
            url.scheme == 'https' and url.netloc in {'www.facebook.com', 'facebook.com', 'm.facebook.com'}
            and url.path not in {'', '/'} and not url.query and not url.fragment
        )
    except ValueError:
        return False


def crawler_command(params, output_dir):
    crawler = params['crawler']
    if crawler not in CRAWLERS[1:]:
        raise AirflowFailException('Unsupported live crawler')

    command = [RUNTIME, '-u', f'{crawler}.py', '--out', str(output_dir)]
    if params['skip_media']:
        command.append('--skip-media')
    if crawler == 'crawl_posts':
        cookies = DATA_ROOT / 'credentials' / 'video-cookies.txt'
        if cookies.is_file():
            command.extend(['--cookies', str(cookies)])
        return [*command, '--', str(source_path(params['source_file']))]

    targets = params['targets'] or []
    if not targets or any(not value.strip() for value in targets):
        raise AirflowFailException('Provide Facebook URLs or Ad Library keywords in targets')
    if crawler == 'fb_feed':
        if not all(is_feed_url(value) for value in targets):
            raise AirflowFailException('Use canonical HTTPS Facebook Feed URLs without query strings or credentials')
        command.append('--headless')
    if params['scrolls'] is not None:
        command.extend(['--scrolls', str(params['scrolls'])])
    return [*command, '--', *targets]


def jsonl_size(path):
    if not stat.S_ISREG(path.stat().st_mode):
        raise AirflowFailException('Expected a regular posts.jsonl file')
    with path.open('rb') as source:
        source.read(1)
        return os.fstat(source.fileno()).st_size


def run_crawler():
    params = get_current_context()['params']
    crawler = params['crawler']
    path = output_file(crawler)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        previous_size = jsonl_size(path)
    except FileNotFoundError:
        previous_size = 0

    LOGGER.info('Running crawler mode %s; JSONL output %s', crawler, path)
    if crawler == 'fixture':
        LOGGER.info('Fixture orchestration: no live crawler is called')
        try:
            with path.open('xb') as fixture:
                fixture.write(FIXTURE)
        except FileExistsError:
            pass
    else:
        command = crawler_command(params, path.parent)
        try:
            subprocess.run(command, cwd=CRAWLER_DIR, check=True, timeout=CRAWL_TIMEOUT.total_seconds())
        except subprocess.CalledProcessError as exc:
            raise AirflowFailException(f'{crawler} exited with code {exc.returncode}') from None
        except subprocess.TimeoutExpired:
            raise AirflowFailException(f'{crawler} exceeded its execution timeout') from None
    return {'crawler': crawler, 'previous_size': previous_size}


def check_output(result):
    path = output_file(result['crawler'])
    try:
        size = jsonl_size(path)
    except OSError as exc:
        raise AirflowFailException(f'Cannot read crawler output {path}: {exc}') from exc
    appended = size - result['previous_size']
    if appended < 0:
        raise AirflowFailException('Crawler output shrank during this run')
    if appended:
        LOGGER.info('Crawler output grew by %d bytes; publishing from the saved checkpoint', appended)
    else:
        LOGGER.info('No new bytes this run; checking for unpublished data from earlier runs')
    return str(path)


def publish_kafka(path):
    bootstrap = os.environ.get('KAFKA_BOOTSTRAP_SERVERS') or 'kafka:19092'
    media_uri_prefix = os.environ.get('AIRFLOW_MEDIA_URI_PREFIX', '').strip() or 's3://posts-media/'
    command = [RUNTIME, '-u', '-m', 'producer', '--input', path,
               '--topic', 'posts.raw', '--bootstrap-servers', bootstrap, '--adapt',
               '--media-uri-prefix', media_uri_prefix]
    LOGGER.info('Publishing %s to posts.raw via %s', path, bootstrap)
    try:
        result = subprocess.run(command, cwd=PROJECT_ROOT, timeout=PUBLISH_TIMEOUT.total_seconds())
    except subprocess.TimeoutExpired:
        raise AirflowException('Kafka Producer exceeded its execution timeout') from None

    if result.returncode == 2:
        # Rows without text or with unknown media cannot become Post Events, and the checkpoint
        # has already moved past them, so failing the run would not recover them.
        LOGGER.warning('Producer skipped records that are not valid Post Events; see the Producer log for byte offsets')
        return
    if result.returncode != 0:
        raise AirflowException(f'Kafka Producer exited with code {result.returncode}')


schedule = os.environ.get('AIRFLOW_CRAWL_SCHEDULE', '').strip() or None
default_crawler = os.environ.get('AIRFLOW_CRAWLER') or 'fixture'
default_targets = json.loads(os.environ.get('AIRFLOW_CRAWLER_TARGETS') or 'null')
default_source = os.environ.get('AIRFLOW_CRAWLER_SOURCE_FILE') or None
if schedule and (
    default_crawler == 'fixture'
    or (default_crawler in {'fb_feed', 'ad_library'} and not default_targets)
    or (default_crawler == 'crawl_posts' and not default_source)
):
    raise ValueError('Configure a live crawler and its inputs before setting AIRFLOW_CRAWL_SCHEDULE')

with DAG(
    dag_id='crawl_to_kafka',
    start_date=pendulum.datetime(2026, 11, 30, tz='Asia/Ho_Chi_Minh'),
    schedule=schedule,
    catchup=False,
    max_active_runs=1,
    params={
        'crawler': Param(default_crawler, type='string', enum=list(CRAWLERS)),
        'targets': Param(default_targets, type=['null', 'array'], items={'type': 'string', 'minLength': 1}),
        'source_file': Param(default_source, type=['null', 'string'],
                             description='Filename in the shared sources directory'),
        'skip_media': Param(False, type='boolean'),
        'scrolls': Param(None, type=['null', 'integer'], minimum=0),
    },
) as dag:
    crawled = task(retries=0, execution_timeout=CRAWL_TIMEOUT + timedelta(minutes=1))(run_crawler)()
    checked = task(retries=0)(check_output)(crawled)
    task(retries=1, retry_delay=timedelta(seconds=30),
         execution_timeout=PUBLISH_TIMEOUT + timedelta(minutes=1))(publish_kafka)(checked)
