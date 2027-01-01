import argparse
import csv
import json
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


GPU_FIELDS = [
    'timestamp_utc',
    'elapsed_seconds',
    'gpu_index',
    'utilization_gpu_percent',
    'memory_used_mib',
    'power_draw_watts',
    'during_training_loop',
]


def relay_child_output(stream, log_file):
    for line in stream:
        print(line, end='', flush=True)
        log_file.write(line)
        log_file.flush()


def sample_gpu(nvidia_smi):
    queries = [
        ('index,utilization.gpu,memory.used,power.draw', True),
        ('index,utilization.gpu,memory.used', False),
    ]
    errors = []
    for fields, has_power in queries:
        try:
            result = subprocess.run(
                [nvidia_smi, f'--query-gpu={fields}', '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            errors.append(str(error))
            continue

        if result.returncode != 0:
            errors.append(result.stderr.strip() or result.stdout.strip() or 'nvidia-smi query failed')
            continue

        rows = []
        for values in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            if not values:
                continue
            values = [value.strip() for value in values]
            if len(values) < 3:
                errors.append(f'unexpected nvidia-smi row: {values!r}')
                continue
            rows.append({
                'gpu_index': values[0],
                'utilization_gpu_percent': values[1],
                'memory_used_mib': values[2],
                'power_draw_watts': values[3] if has_power and len(values) > 3 else '',
            })
        if rows:
            return rows, None

    return [], '; '.join(errors) or 'nvidia-smi returned no GPU rows'


def main():
    parser = argparse.ArgumentParser(
        description='Run bigram-v6.py while recording system-wide NVIDIA GPU metrics.'
    )
    parser.add_argument(
        '--script',
        type=Path,
        default=Path(__file__).with_name('bigram-v6.py'),
        help='training script to run (default: bigram-v6.py beside this runner)',
    )
    parser.add_argument(
        '--sample-interval',
        type=float,
        default=1.0,
        help='seconds between GPU samples (default: 1.0)',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        help='directory for logs and CSV (default: profile_runs/<timestamp>)',
    )
    args = parser.parse_args()

    script = args.script.resolve()
    if not script.is_file():
        parser.error(f'training script does not exist: {script}')
    if args.sample_interval <= 0:
        parser.error('--sample-interval must be greater than zero')

    run_stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output_dir = args.output_dir or script.parent / 'profile_runs' / run_stamp
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / 'training.log'
    metrics_path = output_dir / 'gpu_metrics.csv'
    summary_path = output_dir / 'profile_summary.json'

    nvidia_smi = shutil.which('nvidia-smi')
    sampler_error = None if nvidia_smi else 'nvidia-smi was not found on PATH'
    samples = []
    process_start = time.monotonic()

    with metrics_path.open('w', newline='', encoding='utf-8') as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=GPU_FIELDS)
        writer.writeheader()

        with log_path.open('w', encoding='utf-8') as log_file:
            print(f'Starting training script with {sys.executable}: {script}', flush=True)
            child = subprocess.Popen(
                [sys.executable, str(script)],
                cwd=script.parent,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            output_thread = threading.Thread(
                target=relay_child_output,
                args=(child.stdout, log_file),
                daemon=True,
            )
            output_thread.start()
            next_sample = process_start
            try:
                while child.poll() is None:
                    now = time.monotonic()
                    if nvidia_smi and now >= next_sample and sampler_error is None:
                        rows, error = sample_gpu(nvidia_smi)
                        sample_elapsed = time.monotonic() - process_start
                        timestamp = datetime.now(timezone.utc).isoformat()
                        if error:
                            sampler_error = error
                        else:
                            for row in rows:
                                sample = {
                                    'timestamp_utc': timestamp,
                                    'elapsed_seconds': round(sample_elapsed, 3),
                                    **row,
                                }
                                samples.append(sample)
                                writer.writerow({**sample, 'during_training_loop': ''})
                            metrics_file.flush()
                            print(
                                f'GPU sample at {sample_elapsed:.1f}s: '
                                f'{len(rows)} GPU(s), metrics written to {metrics_path}',
                                flush=True,
                            )
                        next_sample = now + args.sample_interval
                    time.sleep(0.1)
                exit_code = child.wait()
                output_thread.join()
                process_finished_utc = datetime.now(timezone.utc).isoformat()
            except KeyboardInterrupt:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                output_thread.join()
                raise

        process_seconds = time.monotonic() - process_start
        training_summary = None
        training_started = None
        with log_path.open(encoding='utf-8') as log_file:
            for line in log_file:
                if line.startswith('TRAINING_SUMMARY '):
                    training_summary = json.loads(line.removeprefix('TRAINING_SUMMARY '))
                elif line.startswith('TRAINING_STARTED '):
                    training_started = json.loads(line.removeprefix('TRAINING_STARTED '))

        training_start = None
        training_end = None
        interval_source = 'not_started'
        if training_summary:
            training_start = datetime.fromisoformat(training_summary['training_started_utc'])
            training_end = datetime.fromisoformat(training_summary['training_finished_utc'])
            interval_source = 'training_summary'
        elif training_started:
            training_start = datetime.fromisoformat(training_started['training_started_utc'])
            training_end = datetime.fromisoformat(process_finished_utc)
            interval_source = 'training_start_to_process_exit'
        training_sample_count = 0
        for sample in samples:
            sample_time = datetime.fromisoformat(sample['timestamp_utc'])
            during_training = training_start is not None and training_start <= sample_time <= training_end
            sample['during_training_loop'] = during_training
            training_sample_count += int(during_training)
        metrics_file.seek(0)
        metrics_file.truncate()
        writer.writeheader()
        writer.writerows(samples)
        metrics_file.flush()

    summary = {
        'training_script': str(script),
        'process_elapsed_seconds': process_seconds,
        'exit_code': exit_code,
        'gpu_metrics_available': bool(samples),
        'gpu_samples': len(samples),
        'gpu_samples_during_training_loop': training_sample_count,
        'training_interval_source': interval_source,
        'training_started_utc': training_start.isoformat() if training_start else None,
        'training_finished_utc': training_end.isoformat() if training_end else None,
        'gpu_metrics_scope': 'system-wide; other GPU workloads can affect these samples',
        'gpu_sampler_error': sampler_error,
        'training_summary': training_summary,
        'training_log': str(log_path),
        'gpu_metrics_csv': str(metrics_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')

    print(f'Training log: {log_path}')
    print(f'GPU metrics CSV: {metrics_path}')
    print(f'Profile summary: {summary_path}')
    print(json.dumps(summary, indent=2))
    if sampler_error:
        print(f'GPU metrics unavailable: {sampler_error}', file=sys.stderr)

    if exit_code != 0:
        with log_path.open(encoding='utf-8') as log_file:
            print(log_file.read(), file=sys.stderr, end='')
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
