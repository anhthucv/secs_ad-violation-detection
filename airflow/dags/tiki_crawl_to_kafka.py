import json
import logging
import os
import stat
import subprocess
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.exceptions import AirflowException
from airflow.sdk import DAG, Param, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path('/opt/se363')
CRAWLER_DIR = PROJECT_ROOT / 'crawler'
DATA_ROOT = Path('/opt/airflow/data')
RUNTIME = '/opt/se363-venv/bin/python'
CRAWL_TIMEOUT = timedelta(minutes=15)
PUBLISH_TIMEOUT = timedelta(minutes=20)
VALID_DOMAINS = ('healthcare', 'pharmaceuticals', 'cosmetics', 'dietary_supplements', 'all')
LIVE_MODES = ('search', 'category', 'both')
VALID_MODES = ('fixture', *LIVE_MODES)
FIXTURE = (
    '{"post_id":"tiki:2768165.50419043","platform":"tiki","post_date":null,'
    '"post_text":"Máy Đo Huyết Áp Cơ Microlife AG1-20 — mẫu demo Tiki pipeline.",'
    '"media_path":"data/media/Tiki_2768165_50419043_01.jpg",'
    '"post_url":"https://tiki.vn/product-p2768165.html?spid=50419043",'
    '"publisher_id":"16081","publisher_name":"Thiết bị y tế An Du",'
    '"publisher_url":"https://tiki.vn/cua-hang/microlife-viet-nam",'
    '"crawled_at":"2026-11-29T15:10:17+00:00","likes":null,"label":null}\n'
    '{"post_id":"tiki:32245493.104954641","platform":"tiki","post_date":null,'
    '"post_text":"Máy đo huyết áp tự động Kachi MK167 - Hàng chính hãng — mẫu demo Tiki pipeline.",'
    '"media_path":"data/media/Tiki_32245493_104954641_01.jpg",'
    '"post_url":"https://tiki.vn/product-p32245493.html?spid=104954641",'
    '"publisher_id":"160749","publisher_name":"Mishio Kachi Official",'
    '"publisher_url":"https://tiki.vn/cua-hang/mishio-mall",'
    '"crawled_at":"2026-11-29T15:10:19+00:00","likes":null,"label":null}\n'
).encode('utf-8')


def output_file(mode=None):
    if mode == 'fixture':
        return DATA_ROOT / 'tiki_fixture' / 'posts.jsonl'
    return DATA_ROOT / 'tiki' / 'posts.jsonl'


def tiki_command(params, output_dir):
    command = [
        RUNTIME, '-u', 'tiki.py',
        '--out', str(output_dir),
        '--max-products', str(params['max_products']),
        '--per-target', str(params['per_target']),
        '--pages', str(params['pages']),
    ]
    if params['skip_media']:
        command.append('--skip-media')

    targets = params['targets'] or []
    if targets:
        if any(not isinstance(value, str) or not value.strip() for value in targets):
            raise AirflowFailException('Provide non-empty Tiki keywords in targets')
        return [*command, '--', *targets]

    mode = params['mode']
    if mode not in LIVE_MODES:
        raise AirflowFailException('Unsupported Tiki crawl mode')
    domains = params['domains'] or ['all']
    if any(domain not in VALID_DOMAINS for domain in domains):
        raise AirflowFailException('Unsupported Tiki domain')

    command.extend(['--mode', mode])
    for domain in domains:
        command.extend(['--domain', domain])
    return command


def jsonl_size(path):
    if not stat.S_ISREG(path.stat().st_mode):
        raise AirflowFailException('Expected a regular posts.jsonl file')
    with path.open('rb') as source:
        source.read(1)
        return os.fstat(source.fileno()).st_size


def run_tiki_crawler():
    params = get_current_context()['params']
    mode = params['mode']
    if mode not in VALID_MODES:
        raise AirflowFailException('Unsupported Tiki crawl mode')
    path = output_file(mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        previous_size = jsonl_size(path)
    except FileNotFoundError:
        previous_size = 0

    LOGGER.info('Running Tiki crawler mode %s; JSONL output %s', mode, path)
    if mode == 'fixture':
        LOGGER.info('Fixture orchestration: no live Tiki API is called')
        try:
            with path.open('xb') as fixture:
                fixture.write(FIXTURE)
        except FileExistsError:
            pass
    else:
        command = tiki_command(params, path.parent)
        try:
            subprocess.run(command, cwd=CRAWLER_DIR, check=True, timeout=CRAWL_TIMEOUT.total_seconds())
        except subprocess.CalledProcessError as exc:
            raise AirflowFailException(f'tiki exited with code {exc.returncode}') from None
        except subprocess.TimeoutExpired:
            raise AirflowFailException('tiki exceeded its execution timeout') from None
    return {'mode': mode, 'previous_size': previous_size}


def check_output(result):
    path = output_file(result.get('mode'))
    try:
        size = jsonl_size(path)
    except OSError as exc:
        raise AirflowFailException(f'Cannot read Tiki crawler output {path}: {exc}') from exc
    appended = size - result['previous_size']
    if appended < 0:
        raise AirflowFailException('Tiki crawler output shrank during this run')
    if appended:
        LOGGER.info('Tiki output grew by %d bytes; publishing from the saved checkpoint', appended)
    else:
        LOGGER.info('No new Tiki bytes this run; checking for unpublished data from earlier runs')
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


schedule = os.environ.get('AIRFLOW_TIKI_SCHEDULE', '').strip() or None
default_domains = json.loads(os.environ.get('AIRFLOW_TIKI_DOMAINS') or '["all"]')
default_mode = os.environ.get('AIRFLOW_TIKI_MODE') or 'fixture'
default_targets = json.loads(os.environ.get('AIRFLOW_TIKI_TARGETS') or 'null')
if schedule and default_mode == 'fixture' and not default_targets:
    raise ValueError('Configure a live Tiki mode or targets before setting AIRFLOW_TIKI_SCHEDULE')

with DAG(
    dag_id='tiki_crawl_to_kafka',
    start_date=pendulum.datetime(2026, 11, 30, tz='Asia/Ho_Chi_Minh'),
    schedule=schedule,
    catchup=False,
    max_active_runs=1,
    params={
        'domains': Param(default_domains, type=['null', 'array'],
                         items={'type': 'string', 'enum': list(VALID_DOMAINS)}),
        'mode': Param(default_mode, type='string', enum=list(VALID_MODES)),
        'targets': Param(default_targets, type=['null', 'array'], items={'type': 'string', 'minLength': 1}),
        'skip_media': Param(False, type='boolean'),
        'max_products': Param(40, type='integer', minimum=0),
        'per_target': Param(10, type='integer', minimum=0),
        'pages': Param(2, type='integer', minimum=1),
    },
) as dag:
    crawled = task(retries=0, execution_timeout=CRAWL_TIMEOUT + timedelta(minutes=1))(run_tiki_crawler)()
    checked = task(retries=0)(check_output)(crawled)
    task(retries=1, retry_delay=timedelta(seconds=30),
         execution_timeout=PUBLISH_TIMEOUT + timedelta(minutes=1))(publish_kafka)(checked)
